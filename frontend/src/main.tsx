import { StrictMode, useEffect, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { Whiteboard } from "./Board";
import { Answer } from "./Answer";
import { api, json, type Board, type DocumentItem, type Element, type Event, type Evidence,
  type Health, type Message, type Session, type Snapshot } from "./types";
import "./styles.css";

const MODES = [
  ["chat", "Диалог"], ["lesson", "Урок"], ["demo", "Демонстрация"], ["article", "Разбор статьи"], ["quiz", "Проверка знаний"],
];
const SHORTCUTS = [
  ["✦", "Объясни attention", "Объясни интуицию self-attention и покажи связь Q, K и V на доске."],
  ["∿", "Нарисуй график", "Нарисуй интерактивный график синуса и объясни, что меняет амплитуда."],
  ["◇", "Проверь знания", "Проверь, понимаю ли я градиентный спуск. Задай один вопрос."],
];
const NEW_BOARD: Board = { revision: 0, page: 1, elements: {} };
const INITIAL_PENDING = "Подключение…";
const SILENT_WAV = "data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==";
const VOICE_PREFERENCE = "visual-tutor-voice";
const LANGUAGE_PREFERENCE = "visual-tutor-languages";
const LANGUAGES = [["ru", "Русский"], ["en", "English"]] as const;
type Language = typeof LANGUAGES[number][0];

function savedLanguages(): Language[] {
  const codes = localStorage.getItem(LANGUAGE_PREFERENCE)?.split(",");
  const valid = LANGUAGES.map(([code]) => code).filter(code => codes?.includes(code));
  return valid.length ? valid : ["ru", "en"];
}

function Logo() {
  return <svg viewBox="0 0 26 26" fill="none" aria-hidden="true">
    <path d="m4 18 5-9 4 6 4-8 5 11M4 21h18" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"/>
    <circle cx="17" cy="7" r="1.7" fill="currentColor"/>
  </svg>;
}

function App() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [sid, setSid] = useState("");
  const [board, setBoard] = useState<Board>(NEW_BOARD);
  const [archive, setArchive] = useState<Board | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [knowledge, setKnowledge] = useState<Evidence[]>([]);
  const [health, setHealth] = useState<Health>();
  const [online, setOnline] = useState(false);
  const [status, setStatus] = useState(INITIAL_PENDING);
  const [mode, setMode] = useState("chat");
  const [tab, setTab] = useState("dialog");
  const [input, setInput] = useState("");
  const [zoom, setZoom] = useState(100);
  const [thinking, setThinking] = useState(false);
  const [voice, setVoice] = useState(() => localStorage.getItem(VOICE_PREFERENCE) === "" ? "" : "auto");
  const [languages, setLanguages] = useState(savedLanguages);
  const [speed, setSpeed] = useState(1);
  const [volume, setVolume] = useState(.8);
  const [recording, setRecording] = useState(false);
  const [micPending, setMicPending] = useState(false);
  const [autoStop, setAutoStop] = useState(true);
  const [busy, setBusy] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [focus, setFocus] = useState<string | null>(null);
  const [replayPage, setReplayPage] = useState<number | null>(null);
  const [audioBlocked, setAudioBlocked] = useState(false);
  const [notice, setNotice] = useState("");
  const [uploading, setUploading] = useState(false);
  const ws = useRef<WebSocket|null>(null);
  const player = useRef<HTMLAudioElement|null>(null);
  const audio = useRef<{ play: () => void; release: () => void } | null>(null);
  const queuedAudio = useRef<Event[]>([]);
  const activeTurn = useRef<string | null>(null);
  const micSetup = useRef<object | null>(null);
  const shortcutHeld = useRef(false);
  const microphone = useRef({start: startShortcutRecording, end: endShortcutRecording});
  const record = useRef<{ ctx: AudioContext; stream: MediaStream; node: AudioWorkletNode }|null>(null);
  const threadEnd = useRef<HTMLDivElement>(null);
  const preferences = useRef({ speed, volume });
  const current = useRef(sid);
  const boardWrites = useRef(Promise.resolve());
  const boardNavigation = useRef(0);
  const initial = useRef(false);

  preferences.current = { speed, volume };
  current.current = sid;
  microphone.current = {start: startShortcutRecording, end: endShortcutRecording};

  const selectSession = (id: string) => {
    setSid(id);
    localStorage.setItem("visual-tutor-session", id);
    setTab("dialog");
  };

  async function newSession() {
    try {
      const value = await api<Session>("/sessions", json("POST", { title: "Новый урок" }));
      setSessions(list => [value, ...list]);
      selectSession(value.id);
    } catch (err) { report(err); }
  }

  function report(err: unknown) {
    setNotice(err instanceof Error ? err.message : "Ошибка приложения");
  }

  async function refresh(id: string) {
    const turn = activeTurn.current;
    const state = await api<Snapshot>("/sessions/" + id);
    if (current.current !== id) return;
    setBoard(old => state.board.revision >= old.revision ? state.board : old);
    if (turn !== activeTurn.current) return;
    setMessages(state.messages);
    setDocs(state.documents);
    setKnowledge(state.knowledge);
  }

  const signal = (msg: unknown) => {
    if (ws.current?.readyState !== WebSocket.OPEN) return false;
    ws.current.send(JSON.stringify(msg));
    return true;
  };

  function silence() {
    queuedAudio.current = [];
    audio.current?.release();
    audio.current = null;
    setPlaying(false);
    setAudioBlocked(false);
    setFocus(null);
    setReplayPage(null);
  }

  function enableAudio() {
    if (player.current) return;
    // Reuse the element allowed to play during the user's interaction.
    const element = new Audio(SILENT_WAV);
    player.current = element;
    void element.play().catch(() => undefined);
  }

  function playNextAudio() {
    if (audio.current) return;
    const next = queuedAudio.current.shift();
    if (!next?.wav) return;
    const binary = atob(next.wav);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
    const source = URL.createObjectURL(new Blob([bytes], {type:"audio/wav"}));
    const a = player.current ?? (player.current = new Audio());
    const clip = { play, release };
    const cues = next.cues ?? [{start_ms:0, focus:next.focus ?? null}];
    let audible = false;
    audio.current = clip;
    setPlaying(true);
    setFocus(null);
    a.src = source;
    a.volume = preferences.current.volume;
    a.playbackRate = preferences.current.speed;
    function release() {
      a.onplaying = null;
      a.onwaiting = null;
      a.onpause = null;
      a.ontimeupdate = null;
      a.onended = null;
      a.onerror = null;
      a.pause();
      URL.revokeObjectURL(source);
    }
    function finish() {
      if (audio.current === clip) {
        release();
        audio.current = null;
        setPlaying(false);
        setAudioBlocked(false);
        setFocus(null);
        playNextAudio();
      }
    }
    function unavailable() {
      if (audio.current !== clip) return;
      setNotice("Браузер не смог воспроизвести аудио.");
      finish();
    }
    function play() {
      void a.play().catch((error: DOMException) => {
        if (audio.current !== clip) return;
        if (error.name === "NotAllowedError") setAudioBlocked(true);
        else unavailable();
      });
    }
    function updateFocus() {
      if (audio.current !== clip || !audible) return;
      let target = null;
      for (const cue of cues) {
        if (cue.start_ms > a.currentTime * 1000) break;
        target = cue.focus;
      }
      setFocus(target);
    }
    a.onplaying = () => {
      if (audio.current !== clip) return;
      audible = true;
      setAudioBlocked(false);
      updateFocus();
    };
    a.ontimeupdate = updateFocus;
    a.onwaiting = a.onpause = () => {
      audible = false;
      if (audio.current === clip) setFocus(null);
    };
    a.onended = finish;
    a.onerror = unavailable;
    play();
  }

  function disconnectMic() {
    shortcutHeld.current = false;
    micSetup.current = null;
    setMicPending(false);
    if (!record.current) return;
    const {ctx, stream, node} = record.current;
    record.current = null;
    node.port.onmessage = null;
    node.disconnect();
    stream.getTracks().forEach(track=>track.stop());
    void ctx.close().catch(() => undefined);
    setRecording(false);
  }

  useEffect(() => {
    if (initial.current) return;
    initial.current = true;
    void api<Health>("/health").then(setHealth).catch(report);
    void api("/model").then(()=>setOnline(true)).catch(()=>setOnline(false));
    void api<Session[]>("/sessions").then(results=>{
      setSessions(results);
      const last = localStorage.getItem("visual-tutor-session");
      if (results.length) selectSession(results.find(item=>item.id===last)?.id ?? results[0].id);
      else void newSession();
    }).catch(report);
  }, []);

  useEffect(() => {
    if (!sid) return;
    activeTurn.current = null;
    setUploading(false);
    setInput(""); setBoard(NEW_BOARD); setArchive(null); setMessages([]); setDocs([]); setKnowledge([]);
    setStatus(INITIAL_PENDING); setBusy(false); setNotice("");
    let closed = false, timer: ReturnType<typeof setTimeout>;
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    function connect() {
      const channel = new WebSocket(`${protocol}//${location.host}/api/sessions/${sid}/live`);
      ws.current = channel;
      channel.onopen = () => {
        if (!closed) {
          setStatus("Готов к уроку");
          void refresh(sid).catch(report);
        }
      };
      channel.onclose = () => {
        if (!closed) {
          activeTurn.current = null;
          setBusy(false); silence(); disconnectMic();
          setStatus("Связь прервана");
          timer = setTimeout(() => { if (!closed) connect(); }, 1400);
        }
      };
      channel.onmessage = ({data}) => {
        if (closed || ws.current !== channel) return;
        const e = JSON.parse(data) as Event;
        if (e.turn && e.turn !== activeTurn.current) return;
        if (e.type === "cancelled" && activeTurn.current) return;
        if (e.type === "status") { setBusy(true); setStatus(e.text ?? "Готовлю ответ"); }
        if (e.type === "user" && e.text) {
          setMessages(old => {
            const updated: Message[] = [...old, {role:"user", content:e.text!}];
            if (!e.voice_only) updated.push({role:"assistant", content:"", transcript:e.transcript, pending:true});
            return updated;
          });
          if (e.voice_only) setStatus("Готовлю голосовой ответ");
        }
        if (e.type === "delta" && e.text) {
          setStatus("Преподаватель отвечает");
          setMessages(old=>{
            const reply = old.at(-1);
            if (reply?.role !== "assistant") return old;
            return [...old.slice(0,-1), {...reply, content:reply.content+e.text}];
          });
        }
        if (e.type === "board" && e.board) {
          const next = e.board;
          setBoard(old => next.revision >= old.revision ? next : old);
        }
        if (e.type === "audio" && e.wav) {
          queuedAudio.current.push(e);
          playNextAudio();
        }
        if (e.type === "cancelled" || e.type === "done" || e.type === "error") {
          if (e.type === "error") { activeTurn.current = null; silence(); }
          setBusy(false); setStatus("Готов к уроку");
          if (!e.replay || e.type === "error") void refresh(sid).catch(report);
        }
        if (e.type === "error" || e.type === "voice_error" || e.type === "board_error") {
          setNotice(e.message ?? "Ошибка ответа");
        }
      };
    }
    connect();
    return () => {
      closed = true; clearTimeout(timer); silence(); disconnectMic(); ws.current?.close();
    };
  }, [sid]);

  useEffect(() => { threadEnd.current?.scrollIntoView({block:"nearest"}); }, [messages]);
  const shownBoard = archive ?? board;
  const pageNumber = shownBoard.page ?? 1;
  const latestPage = board.page ?? 1;
  useEffect(() => { setZoom(100); }, [pageNumber, sid]);

  useEffect(() => {
    function handleShortcut(event: KeyboardEvent) {
      if (event.defaultPrevented || event.repeat || event.isComposing || event.code !== "KeyM" ||
          !event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      microphone.current.start();
    }
    function releaseShortcut(event: KeyboardEvent) {
      if (event.code === "KeyM" || (event.key === "Alt" && !event.altKey)) microphone.current.end();
    }
    const releaseOnBlur = () => microphone.current.end();
    window.addEventListener("keydown", handleShortcut);
    window.addEventListener("keyup", releaseShortcut);
    window.addEventListener("blur", releaseOnBlur);
    return () => {
      window.removeEventListener("keydown", handleShortcut);
      window.removeEventListener("keyup", releaseShortcut);
      window.removeEventListener("blur", releaseOnBlur);
    };
  }, []);

  function send(text: string, selectedMode = mode) {
    if (!text.trim() || recording || micSetup.current) return;
    if (ws.current?.readyState !== WebSocket.OPEN) {
      setNotice("Соединение устанавливается. Повторите отправку."); return;
    }
    if (busy || audio.current) stop();
    if (voice) enableAudio();
    const request_id = crypto.randomUUID();
    if (!signal({type:"turn", request_id, text:text.trim(), mode:selectedMode, voice:voice||null, thinking, languages})) {
      setNotice("Соединение устанавливается. Повторите отправку."); return;
    }
    activeTurn.current = request_id;
    boardNavigation.current++;
    setReplayPage(null);
    setArchive(null);
    setInput(""); setBusy(true); setNotice(""); setTab("dialog");
  }

  function stop() {
    activeTurn.current = null; silence(); disconnectMic();
    signal({type:"cancel"}); setBusy(false);
  }

  function replay(message: Message, message_index: number) {
    if (busy || record.current || micSetup.current) return;
    if (ws.current?.readyState !== WebSocket.OPEN) {
      setNotice("Соединение устанавливается. Повторите озвучку."); return;
    }
    if (audio.current) stop();
    enableAudio();
    const request_id = crypto.randomUUID();
    if (!signal({type:"replay", request_id, message_index, content:message.content})) return;
    activeTurn.current = request_id;
    setBusy(true); setNotice("");
    setReplayPage(message.board_page ?? null);
    if (message.board_page !== undefined) void showBoardPage(message.board_page);
  }

  function endRecording() {
    if (!record.current) return;
    disconnectMic();
    const request_id = crypto.randomUUID();
    if (signal({type:"audio_end", request_id, mode, voice:voice||null, thinking, languages})) {
      activeTurn.current = request_id;
      boardNavigation.current++;
      setArchive(null);
      setBusy(true);
    }
  }

  function toggleLanguage(language: Language) {
    const next = languages.includes(language)
      ? languages.filter(item => item !== language)
      : [...languages, language];
    if (!next.length) return;
    localStorage.setItem(LANGUAGE_PREFERENCE, next.join(","));
    setLanguages(next);
  }

  function toggleRecording() {
    if (record.current) endRecording();
    else if (current.current && health?.input) {
      setTab("dialog");
      void startRecording();
    }
  }

  function startShortcutRecording() {
    if (!current.current || !health?.input || shortcutHeld.current) return;
    setTab("dialog");
    if (record.current || micSetup.current) shortcutHeld.current = true;
    else void startRecording(true);
  }

  function endShortcutRecording() {
    if (!shortcutHeld.current) return;
    if (record.current) endRecording();
    else disconnectMic();
  }

  async function startRecording(hold = false) {
    if (!health?.input || record.current || micSetup.current) return;
    setNotice("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setNotice("Микрофон доступен при открытии локального адреса или HTTPS."); return;
    }
    if (busy || audio.current) stop();
    shortcutHeld.current = hold;
    if (voice) enableAudio();
    let ctx: AudioContext | undefined, stream: MediaStream | undefined;
    const id = current.current;
    const setup = {};
    micSetup.current = setup;
    setMicPending(true);
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio:{channelCount:1, echoCancellation:true, noiseSuppression:true, autoGainControl:true},
      });
      if (micSetup.current !== setup || current.current !== id) {
        stream.getTracks().forEach(track=>track.stop());
        return;
      }
      ctx = new AudioContext();
      await ctx.audioWorklet.addModule("/capture.js");
      await ctx.resume();
      if (micSetup.current !== setup || current.current !== id) {
        stream.getTracks().forEach(track=>track.stop());
        await ctx.close();
        return;
      }
      if (!signal({type:"audio_start"})) throw new Error("Сеанс недоступен");
      activeTurn.current = null;
      silence();
      const node = new AudioWorkletNode(ctx,"tutor-capture");
      record.current = {ctx,stream,node};
      setRecording(true); setBusy(false); setStatus("Слушаю");
      let samples = 0, quiet = 0, heard = false;
      node.port.onmessage = ({data}) => {
        const socket = ws.current;
        if (socket?.readyState !== WebSocket.OPEN || socket.bufferedAmount > 64_000) {
          stop(); setNotice("Задержка соединения. Запись остановлена."); return;
        }
        const chunk = new Int16Array(data as ArrayBuffer);
        socket.send(data);
        samples += chunk.length;
        if (autoStop && !shortcutHeld.current) {
          const rms = Math.sqrt(chunk.reduce((acc,n)=>acc+(n/32768)**2,0)/chunk.length);
          if (rms > 0.021) { heard = true; quiet = 0; }
          else if (heard) quiet += chunk.length;
          if (samples >= 16_000 && quiet > 14_400) endRecording();
        }
        if (samples >= 1_424_000) endRecording();
      };
      const source = ctx.createMediaStreamSource(stream);
      source.connect(node);
      const mute = ctx.createGain(); mute.gain.value = 0; node.connect(mute); mute.connect(ctx.destination);
    } catch (err) {
      stream?.getTracks().forEach(track=>track.stop());
      void ctx?.close().catch(()=>undefined);
      if (micSetup.current === setup) {
        disconnectMic();
        report(err);
      }
    } finally {
      if (micSetup.current === setup) {
        micSetup.current = null;
        setMicPending(false);
      }
    }
  }

  async function showBoardPage(page: number) {
    const id = current.current;
    const request = ++boardNavigation.current;
    if (page === latestPage) { setArchive(null); return; }
    try {
      const saved = await api<Board>(`/sessions/${id}/board/${page}`);
      if (current.current === id && request === boardNavigation.current) setArchive(saved);
    } catch (err) {
      if (current.current === id && request === boardNavigation.current) report(err);
    }
  }

  async function patchBoard(action: object) {
    const id = current.current;
    try {
      const updated = await api<Board>(`/sessions/${id}/board`, json("PATCH", action));
      if (id === current.current) setBoard(old=>updated.revision>=old.revision ? updated : old);
    } catch (err) { report(err); if (id === current.current) void refresh(id).catch(report); }
  }

  function parameter(el: Element, key: string, value: number) {
    const parameters = {...el.parameters, [key]:value};
    const id = current.current;
    boardWrites.current = boardWrites.current.then(async () => {
      if (id===current.current) await patchBoard({op:"update",changes:{[el.id]:{parameters}}});
    });
  }

  async function upload(file: File | undefined) {
    if (!file) return;
    const id = current.current;
    setUploading(true);
    try {
      const document = await api<DocumentItem>(`/sessions/${id}/documents?name=${encodeURIComponent(file.name)}`,
        { method:"POST", headers:{"Content-Type":"application/octet-stream"},body:file });
      if (id===current.current) setDocs(items=>[document,...items]);
    } catch (err) { report(err); }
    finally { if (id === current.current) setUploading(false); }
  }

  async function dropDocument(doc: DocumentItem) {
    const id = current.current;
    try {
      await api(`/sessions/${id}/documents/${doc.id}`,{method:"DELETE"});
      if (id===current.current) setDocs(list=>list.filter(item=>item.id!==doc.id));
    } catch (err) { report(err); }
  }

  async function rename() {
    const name = prompt("Название урока", sessions.find(item=>item.id===sid)?.title);
    if (!name?.trim()) return;
    try {
      await api(`/sessions/${sid}`,json("PATCH",{title:name.trim()}));
      setSessions(old=>old.map(item=>item.id===sid?{...item,title:name.trim()}:item));
    } catch (err) { report(err); }
  }

  async function dropSession() {
    if (!confirm("Удалить этот урок и связанные данные?")) return;
    try {
      await api(`/sessions/${sid}`,{method:"DELETE"});
      const remaining = sessions.filter(s=>s.id!==sid); setSessions(remaining);
      if (remaining.length) selectSession(remaining[0].id);
      else await newSession();
    } catch (err) { report(err); }
  }

  async function editEvidence(item: Evidence, remove = false) {
    const id = current.current;
    try {
      if (remove) await api(`/sessions/${id}/knowledge?concept=${encodeURIComponent(item.concept)}`,{method:"DELETE"});
      else {
        const response = prompt("Уровень освоения от 0 до 100", String(Math.round(item.score*100)));
        if (response===null || !response.trim()) return;
        const score = Number(response)/100;
        if (!Number.isFinite(score)||score<0||score>1) throw new Error("Введите число от 0 до 100");
        await api(`/sessions/${id}/knowledge`,json("PUT",{...item,score}));
      }
      await refresh(id);
    } catch (err) { report(err); }
  }

  const active = sessions.find(item=>item.id===sid);
  const boardSize = Object.keys(shownBoard.elements).length;
  return <div className="app-shell">
    <header className="topbar">
      <div className="brand"><span className="brand-icon"><Logo/></span><span>Visual Tutor<small>УЧЕБНАЯ СТУДИЯ</small></span></div>
      <div className="top-center"><span>Рабочее пространство</span><b>/</b><strong>{active?.title ?? "Урок"}</strong></div>
      <div className="model-status"><i className={online?"active":""}/>{online?"Локальная модель":"Модель недоступна"}</div>
    </header>
    <div className="layout">
      <aside className="sidebar">
        <button className="new-session" onClick={() => void newSession()}><span>＋</span> Новый урок</button>
        <h2>МОИ УРОКИ</h2>
        <div className="session-list">{sessions.map((item,i)=>
          <button aria-current={item.id===sid?"page":undefined} className={item.id===sid?"selected":""}
            key={item.id} onClick={()=>selectSession(item.id)}>
            <span aria-hidden="true">▤</span><span>{item.title}</span><small>{String(sessions.length-i).padStart(2,"0")}</small>
          </button>
        )}</div>
        <div className="sidebar-foot">
          <span className="private-dot"/> Данные хранятся локально
          <div className="session-actions">
            <button onClick={()=>void rename()} disabled={!sid}>Переименовать</button>
            <button onClick={()=>void dropSession()} disabled={!sid||busy||playing}>Удалить урок</button>
          </div>
        </div>
      </aside>
      <main className="workspace">
        <section className="board-panel" aria-label="Доска">
          <header className="board-header">
            <div><span className="section-kicker">УЧЕБНАЯ ДОСКА</span><h1>Интерактивная доска</h1></div>
            <div className="board-tools">
              <button title="Уменьшить" onClick={()=>setZoom(x=>Math.max(50,x-10))}>−</button>
              <button className="zoom" title="Сбросить масштаб" onClick={()=>setZoom(100)}>{zoom}%</button>
              <button title="Увеличить" onClick={()=>setZoom(x=>Math.min(180,x+10))}>＋</button>
              <button title="Очистить доску" onClick={()=>void patchBoard({op:"clear",expected_revision:board.revision})}
                disabled={!boardSize||!!archive||busy||playing} aria-label="Очистить доску">⌫</button>
            </div>
          </header>
          <div className="board-area">
            <Whiteboard key={pageNumber} board={shownBoard}
              focus={replayPage === null || replayPage === pageNumber ? focus : null} scale={zoom}
              disabled={!sid||!!archive||busy||playing} onParameter={parameter}
              add={()=>void patchBoard({op:"add",expected_revision:board.revision,elements:[{
                id:"sine-"+crypto.randomUUID(),kind:"function_plot",label:"Синусоида",x:130,y:110,width:650,height:330,
                simulation:"sine",parameters:{a:1,b:1,c:0},style:{fill:"#eee9fa",stroke:"#6c53c1"},
              }]})}/>
          </div>
          <footer className="board-footer">
            <span><i/> {boardSize ? `Объекты: ${boardSize}` : "Свободное поле"}</span>
            {latestPage > 1 ? <nav className="board-pages" aria-label="Страницы доски">
              <button aria-label="Предыдущая доска" onClick={()=>void showBoardPage(pageNumber-1)}
                disabled={pageNumber===1||busy||playing||recording}>‹</button>
              <span>Доска {pageNumber} из {latestPage}</span>
              <button aria-label="Следующая доска" onClick={()=>void showBoardPage(pageNumber+1)}
                disabled={pageNumber===latestPage||busy||playing||recording}>›</button>
            </nav> : <span>Ревизия {shownBoard.revision}</span>}
          </footer>
        </section>
        <aside className="tutor-panel">
          <header className="tutor-header">
            <div className="tutor-avatar" aria-hidden="true">✦</div>
            <div><h2>Преподаватель</h2><small role="status">{audioBlocked ? "Звук ожидает разрешения" : playing ? "Озвучиваю ответ" : status}</small></div>
          </header>
          <nav className="tabs" aria-label="Панель урока">
            <button className={tab==="dialog"?"current":""} onClick={()=>setTab("dialog")}>Диалог</button>
            <button className={tab==="docs"?"current":""} onClick={()=>setTab("docs")}>Материалы</button>
            <button className={tab==="learn"?"current":""} onClick={()=>setTab("learn")}>Знания</button>
          </nav>
          {notice && <div className="notice" role="alert"><span>{notice}</span><button onClick={()=>setNotice("")} aria-label="Закрыть уведомление">×</button></div>}
          {audioBlocked && <button className="outline" type="button" onClick={()=>audio.current?.play()}>Воспроизвести звук</button>}
          {tab==="dialog" ? <>
            <div className="conversation" aria-label="История диалога">
              {messages.length ? messages.map((msg,i)=>
                <div className={`message ${msg.role}`} key={i}>
                  <span>{msg.role==="user" ? "Вы" : msg.transcript ? "Транскрипт Tutor" : "Visual Tutor"}</span>
                  {msg.role === "assistant"
                    ? <><Answer text={msg.content || (busy ? "…" : "")} transcript={msg.transcript}/>
                      <div className="answer-actions">
                        {msg.transcript && msg.content.trim() && !msg.pending &&
                          <button className="answer-board" type="button" disabled={busy||recording||micPending}
                            onClick={()=>replay(msg,i)}>Озвучить</button>}
                        {msg.board_page && <button className="answer-board" disabled={busy||playing||recording}
                          onClick={()=>void showBoardPage(msg.board_page!)}>Доска {msg.board_page}</button>}
                      </div>
                    </>
                    : <p>{msg.content}</p>}
                </div>
              ) : <div className="welcome">
                <span className="greeting-icon" aria-hidden="true">✳</span>
                <h3>С чего начнём?</h3>
                <p>Задайте вопрос, начните урок или попросите показать идею на доске.</p>
                <div className="suggestions">{SHORTCUTS.map(([symbol,label,prompt],i)=>
                  <button key={label} onClick={()=>{const type=["chat","demo","quiz"][i];setMode(type);send(prompt,type);}}
                    disabled={busy||playing||!sid}><span>{symbol}</span> {label}<small>↗</small></button>
                )}</div>
              </div>}
              <div ref={threadEnd}/>
            </div>
            <form className="composer" onSubmit={(e: FormEvent)=>{e.preventDefault();send(input);}}>
              <div className="mode-row">
                <label>Режим <select value={mode} onChange={e=>setMode(e.target.value)}>{MODES.map(([id,text])=><option value={id} key={id}>{text}</option>)}</select></label>
                <label className="deep-toggle"><input type="checkbox" checked={thinking} onChange={e=>setThinking(e.target.checked)}/> Подробно</label>
              </div>
              <label className="sr-only" htmlFor="prompt">Сообщение преподавателю</label>
              <textarea id="prompt" placeholder="Задайте вопрос…" value={input} maxLength={12000} onChange={e=>setInput(e.target.value)}
                onKeyDown={e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send(input);}}}/>
              <div className="composer-buttons">
                <button type="button" className={recording?"recording":"outline"} disabled={!health?.input||micPending}
                  onClick={toggleRecording} aria-keyshortcuts="Alt+M"
                  title={health?.input?"Удерживайте Alt+M для записи, отпустите для отправки":"Локальная STT-модель не настроена"}>
                  {recording?"■ Завершить запись":micPending?"Подключаю микрофон…":"♩ Микрофон"} <kbd>Alt+M</kbd>
                </button>
                <button type="button" className="ghost" onClick={stop} aria-label="Остановить ответ">■</button>
                <button className="send" type="submit" disabled={!input.trim()||recording||micPending||!sid} aria-label="Отправить сообщение">↑</button>
              </div>
              <details className="voice-settings">
                <summary>Языки и звук</summary>
                <fieldset className="conversation-languages" disabled={recording || micPending}>
                  <legend>Языки общения</legend>
                  {LANGUAGES.map(([code, label]) => <label key={code}>
                    <input type="checkbox" checked={languages.includes(code)}
                      disabled={languages.length === 1 && languages.includes(code)}
                      onChange={() => toggleLanguage(code)}/> {label}
                  </label>)}
                </fieldset>
                <label><input type="checkbox" checked={!!voice} onChange={e=>{
                  const next = e.target.checked ? "auto" : "";
                  setVoice(next); localStorage.setItem(VOICE_PREFERENCE, next);
                }}/> Озвучивать ответы</label>
                <label>Скорость <input type="range" min=".65" max="1.6" step=".05" value={speed} onChange={e=>setSpeed(+e.target.value)}/></label>
                <label>Громкость <input type="range" min="0" max="1" step=".05" value={volume} onChange={e=>setVolume(+e.target.value)}/></label>
                <label><input type="checkbox" checked={autoStop} onChange={e=>setAutoStop(e.target.checked)}/> Завершать запись после паузы</label>
              </details>
            </form>
          </> : tab==="docs" ? <div className="tab-content">
            <h3>Материалы урока</h3>
            <p>Загрузите PDF, Markdown или текст для разбора с указанием страниц.</p>
            <input aria-label="Загрузить материал" type="file" accept=".pdf,.txt,.md" disabled={uploading}
              onChange={e=>{void upload(e.target.files?.[0]);e.target.value="";}}/>
            {uploading && <p role="status">Индексирую материал…</p>}
            {docs.map(doc=><div className="item" key={doc.id}><div><strong>{doc.title}</strong><small>{doc.chunks} фрагм.</small></div>
              <button onClick={()=>void dropDocument(doc)} aria-label={`Удалить ${doc.title}`}>×</button></div>)}
          </div> : <div className="tab-content">
            <h3>Освоенные темы</h3>
            <p>Здесь сохраняются ответы и оценки из режима «Проверка знаний».</p>
            {knowledge.map(item=><div className="evidence" key={item.concept}>
              <strong>{item.concept} · {Math.round(item.score*100)}%</strong><p>{item.feedback}</p>
              <blockquote>{item.evidence}</blockquote>
              <button className="outline" onClick={()=>void editEvidence(item)}>Изменить</button>
              <button className="ghost" onClick={()=>void editEvidence(item,true)}>Удалить</button>
            </div>)}
          </div>}
          <footer className="tutor-footer"><i className="private-dot"/>{health?.model ?? "Visual Tutor"}</footer>
        </aside>
      </main>
    </div>
  </div>;
}

createRoot(document.getElementById("root")!).render(<StrictMode><App/></StrictMode>);
