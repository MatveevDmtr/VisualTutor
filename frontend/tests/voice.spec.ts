import { expect, test } from "@playwright/test";

test("hold Alt+M through a pause and submit once on release", async ({page, request}) => {
  const created = await request.post("/api/sessions", {data:{title:"Microphone hold verification"}});
  const {id} = await created.json();
  const path = "/api/sessions/" + id;
  const commands: string[] = [];
  try {
    await page.route("/api/health", route => route.fulfill({json:{ok:true, input:true, voices:[]}}));
    await page.routeWebSocket(path + "/live", socket => {
      socket.onMessage(payload => {
        if (typeof payload !== "string") return;
        const event = JSON.parse(payload);
        commands.push(event.type);
        if (event.type === "audio_end") socket.send(JSON.stringify({type:"done", turn:event.request_id}));
      });
    });
    await page.addInitScript(session => {
      localStorage.setItem("visual-tutor-session",session);
      const NativeNode = AudioWorkletNode;
      window.AudioWorkletNode = class extends NativeNode {
        constructor(ctx: BaseAudioContext, name: string) {
          super(ctx,name);
          Object.assign(window,{micFrame: (amplitude: number) => {
            const pcm = new Int16Array(4000).fill(amplitude);
            this.port.dispatchEvent(new MessageEvent("message",{data:pcm.buffer}));
          }});
        }
      };
      navigator.mediaDevices.getUserMedia = async () => {
        const ctx = new AudioContext();
        const stream = ctx.createMediaStreamDestination().stream;
        Object.assign(window, {testTrack: stream.getAudioTracks()[0]});
        await new Promise<void>(resolve => {
          Object.assign(window,{allowTestMic:resolve});
        });
        void ctx.close();
        return stream;
      };
    },id);
    await page.goto("/");
    const start = page.getByRole("button",{name:/Микрофон/});
    const recording = page.getByRole("button",{name:/Завершить запись/});
    await expect(start).toBeEnabled();
    await page.keyboard.down("Alt");
    await page.keyboard.down("m");
    await page.evaluate("window.allowTestMic()");
    await expect(recording).toBeVisible();
    await page.evaluate("window.micFrame(12000); for(let i=0;i<4;i++) window.micFrame(0)");
    await expect(recording).toBeVisible();
    expect(commands).toEqual(["audio_start"]);
    await page.keyboard.up("Alt");
    await page.keyboard.up("m");
    await expect.poll(()=>commands).toEqual(["audio_start","audio_end"]);
    await expect(start).toBeEnabled();

    // Releasing before microphone permission resolves must not start a later recording.
    await page.keyboard.down("Alt");
    await page.keyboard.down("m");
    await expect(page.getByRole("button",{name:/Подключаю микрофон/})).toBeVisible();
    await page.keyboard.up("m");
    await page.keyboard.up("Alt");
    await page.evaluate("window.allowTestMic()");
    await expect.poll(()=>page.evaluate("window.testTrack.readyState")).toBe("ended");
    await expect(start).toBeEnabled();
    expect(commands).toEqual(["audio_start","audio_end"]);

    await start.click();
    await page.evaluate("window.allowTestMic()");
    await expect(recording).toBeVisible();
    await page.evaluate("window.micFrame(12000); for(let i=0;i<4;i++) window.micFrame(0)");
    await expect.poll(()=>commands).toEqual(["audio_start","audio_end","audio_start","audio_end"]);
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(path)).status()).toBe(204);
  }
});

test("start the microphone with Alt+M and play a response with the default voice", async ({ page, request }) => {
  test.skip(!process.env.TUTOR_BROWSER_MIC_WAV, "Requires a 16 kHz mono PCM test recording");
  test.setTimeout(60_000);
  const created = await request.post("/api/sessions", { data: { title: "Browser voice verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  try {
    await page.addInitScript((session) => {
      localStorage.setItem("visual-tutor-session", session);
      // Observe actual playback on the dynamically created media element.
      const play = HTMLMediaElement.prototype.play;
      HTMLMediaElement.prototype.play = function () {
        this.addEventListener("playing", () => {
          if (this.currentSrc.startsWith("blob:")) document.documentElement.dataset.voicePlayback = "started";
        }, { once: true });
        return play.call(this);
      };
    }, id);
    await page.goto("/");
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: /Микрофон/ })).toBeEnabled();
    await page.keyboard.down("Alt");
    await page.keyboard.down("m");
    await expect(page.getByRole("button", { name: /Завершить запись/ })).toBeVisible();
    await page.waitForTimeout(3500);
    await expect(page.getByRole("button", { name: /Завершить запись/ })).toBeVisible();
    await page.keyboard.up("m");
    await page.keyboard.up("Alt");
    await expect(page.getByText(/сколько будет (два|2) плюс (два|2)/i).first()).toBeVisible({ timeout: 25_000 });
    await expect(page.locator("html")).toHaveAttribute("data-voice-playback", "started", { timeout: 30_000 });
    await page.getByRole("button", { name: "Остановить ответ" }).click();
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(`/api/sessions/${id}`)).status()).toBe(204);
  }
});

test("draw attention and retain the spoken answer when autoplay needs permission", async ({ page, request }) => {
  test.skip(!process.env.TUTOR_BROWSER_LIVE && !process.env.TUTOR_BROWSER_MIC_WAV, "Requires the live speech-enabled deployment");
  test.setTimeout(210_000);
  const created = await request.post("/api/sessions", { data: { title: "Attention playback verification" } });
  expect(created.status()).toBe(201);
  const { id } = await created.json();
  try {
    await page.addInitScript((session) => {
      localStorage.setItem("visual-tutor-session", session);
      const play = HTMLMediaElement.prototype.play;
      let blocked = false;
      HTMLMediaElement.prototype.play = function () {
        if (!blocked && this.src.startsWith("blob:")) {
          blocked = true;
          return Promise.reject(new DOMException("Test autoplay policy", "NotAllowedError"));
        }
        if (this.src.startsWith("blob:")) {
          this.playbackRate = 3;
          this.addEventListener("ended", () => {
            if (this.currentTime >= this.duration - 0.05) document.documentElement.dataset.voicePlayback = "finished";
          }, {once:true, capture:true});
        }
        return play.call(this);
      };
    }, id);
    await page.goto("/");
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
    const prompt = page.getByRole("textbox", { name: "Сообщение преподавателю" });
    await prompt.fill("Нарисуй мне схему механизма внимания");
    await prompt.press("Enter");
    const play = page.getByRole("button", { name: "Воспроизвести звук" });
    await expect(play).toBeVisible({ timeout: 135_000 });
    await expect(page.getByRole("img", { name: "Объекты учебной доски" })).toBeVisible({ timeout: 20_000 });
    expect(await page.locator("[data-object]").count()).toBeGreaterThan(4);
    const stored = await request.get(`/api/sessions/${id}`);
    expect((await stored.json()).board.revision).toBeGreaterThan(0);
    const focus = page.locator("[data-narration-focus]");
    await expect(focus).toHaveCount(0);
    await play.click();
    await expect(play).toHaveCount(0);
    await expect(focus).toHaveCount(1, { timeout: 30_000 });
    await expect(page.locator("html")).toHaveAttribute("data-voice-playback", "finished", {timeout:60_000});
    await expect(focus).toHaveCount(0);
    await expect(page.getByText("Готов к уроку", { exact: true })).toBeVisible();
  } finally {
    await page.close();
    await expect.poll(async () => (await request.delete(`/api/sessions/${id}`)).status()).toBe(204);
  }
});
