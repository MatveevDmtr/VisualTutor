import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { Board as Scene, Element } from "./types";

function samples(el: Element): number[][] {
  if (el.values.length) return el.values;
  const { a = 1, b = 1, c = 0 } = el.parameters;
  return Array.from({ length: 121 }, (_, i) => {
    const x = i / 10 - 6;
    return [x, el.simulation === "sine" || el.simulation === "pendulum"
      ? a * Math.sin(b * x) + c : a * x * x + b * x + c];
  });
}

function Plot({ el }: { el: Element }) {
  const vals = samples(el).filter(row => row.length >= 2);
  const a = Math.max(1, ...vals.map(([x]) => Math.abs(x)));
  const b = Math.max(1, ...vals.map(([,y]) => Math.abs(y)));
  const wx = el.width - 38, wy = el.height - 60;
  const p = (x: number, y: number) => [el.width/2 + x/a*wx/2, 28 + wy/2 - y/b*wy/2];
  const [originX, originY] = p(0, 0);
  return <>
    <rect width={el.width} height={el.height} rx={12} fill="#ffffff" stroke="#ddd8e6"/>
    <path d={`M19 ${originY}H${el.width-19}M${originX} 28V${el.height-32}`} stroke="#9c94ac" />
    {el.kind === "scatter_plot"
      ? vals.map(([x,y],i) => <circle key={i} cx={p(x,y)[0]} cy={p(x,y)[1]} r={3.5} fill="#664fc6"/>)
      : el.kind !== "coordinate_system" && <polyline points={vals.map(([x,y]) => p(x,y).join(",")).join(" ")}
        fill="none" stroke={el.style.stroke} strokeWidth={2.5} />}
    <text x={16} y={19} className="chart-label">{el.label || "График"}</text>
    <text x={el.width-17} y={originY-5} textAnchor="end" className="axis-label">x</text>
    <text x={originX+7} y={34} className="axis-label">y</text>
  </>;
}

function Grid({ el }: { el: Element }) {
  const rows = el.values;
  const cols = Math.max(1, ...rows.map(row => row.length));
  const w = el.width/cols, h = (el.height-30)/Math.max(1, rows.length);
  const max = Math.max(1, ...rows.flat().map(Math.abs));
  return <>
    <text x={0} y={17} className="chart-label">{el.label || el.kind}</text>
    {rows.map((row,i) => row.map((val,j) => <g key={i+":"+j}>
      <rect x={j*w} y={22+i*h} width={w} height={h}
        fill={el.kind === "heatmap" ? `hsl(252 62% ${93-54*Math.abs(val)/max}%)` : "#f2eef9"} stroke="#ffffff"/>
      {w >= 26 && h >= 16 && <text x={(j+.5)*w} y={22+(i+.5)*h} textAnchor="middle"
        dominantBaseline="central" fontSize={Math.min(16, h*.58)}
        fill={el.kind==="heatmap" && Math.abs(val)/max>.7 ? "#fff" : "#30264e"}>{Number(val.toFixed(2))}</text>}
    </g>))}
  </>;
}

function VectorField({ el }: { el: Element }) {
  const n = 8, w = el.width/n, h = (el.height-32)/n;
  return <>
    <rect width={el.width} height={el.height} fill="#faf8ff" rx={12} stroke="#ded8f0"/>
    <text x={12} y={19} className="chart-label">{el.label || "Векторное поле"}</text>
    {Array.from({length:n*n}, (_,i) => {
      const cx = w*(i%n+.5), cy = 26+h*(Math.floor(i/n)+.5);
      const [a,b] = el.values[i] ?? [-(cy-el.height/2), cx-el.width/2];
      const norm = Math.max(1, Math.hypot(a,b));
      return <line key={i} x1={cx} y1={cy} x2={cx+a/norm*w*.36} y2={cy+b/norm*h*.36}
        stroke={el.style.stroke} markerEnd="url(#arrowhead)"/>;
    })}
  </>;
}

function Pendulum({ el }: { el: Element }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const start = performance.now();
    let frame = 0;
    const tick = (now: number) => { setElapsed((now-start)/1000); frame = requestAnimationFrame(tick); };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, []);
  const theta = (el.parameters.a ?? .7) * Math.cos(elapsed * Math.sqrt(9.81/Math.max(.1,el.parameters.b ?? 1)));
  const x = el.width/2 + Math.sin(theta) * (el.height*.64);
  const y = 36 + Math.cos(theta) * (el.height*.64);
  return <>
    <rect width={el.width} height={el.height} rx={12} fill="#fff" stroke="#ddd8e6"/>
    <text x={15} y={20} className="chart-label">{el.label || "Математический маятник"}</text>
    <line x1={el.width/2} y1={36} x2={x} y2={y} stroke={el.style.stroke} strokeWidth={3}/>
    <circle cx={x} cy={y} r={10} fill="#6d54c2"/>
  </>;
}

function isConnector(el: Element) {
  return el.kind === "connector" || el.kind === "graph_edge";
}

function edgeDistance(el: Element, dx: number, dy: number) {
  if (el.kind === "circle" || el.kind === "graph_node") {
    return 1 / Math.hypot(2 * dx / el.width, 2 * dy / el.height);
  }
  if (el.kind === "diamond") return 1 / (2 * Math.abs(dx) / el.width + 2 * Math.abs(dy) / el.height);
  return Math.min(el.width / (2 * Math.abs(dx)), el.height / (2 * Math.abs(dy)));
}

function Formula({ latex, display = false }: { latex: string; display?: boolean }) {
  const container = useRef<HTMLSpanElement>(null);
  const content = useRef<HTMLSpanElement>(null);
  const html = useMemo(() => {
    const raw = latex.trim();
    // Preserve LaTeX row endings while correcting double-escaped commands in generated JSON.
    const commands = /\\{1,2}begin\{/.test(raw)
      ? /(?<!\\)\\\\(?=(?:[A-Za-z]{2,}\{|left\b|right\b|top\b|cdot\b|times\b|sqrt\b|partial\b|mid\b))/g
      : /(?<!\\)\\\\(?=[A-Za-z]{2,}\b)/g;
    const source = raw.replace(/(?<!\\)\\\\\\\\(?!\\)/g, "\\\\").replace(commands, "\\");
    const delimited = source.match(/^\$\$([\s\S]+)\$\$$|^\$([^$]+)\$$|^\\\(([\s\S]+)\\\)$|^\\\[([\s\S]+)\\\]$/);
    const math = delimited?.slice(1).find(Boolean) ?? source;
    const options = {
      throwOnError: false, trust: false, maxExpand: 200, maxSize: 5, strict: "ignore",
      displayMode: display,
    } as const;
    const rendered = katex.renderToString(math, options);
    if (source !== raw && rendered.includes("katex-error")) {
      return katex.renderToString(raw, options);
    }
    return rendered;
  }, [latex, display]);
  useLayoutEffect(() => {
    const outer = container.current!, inner = content.current!;
    const fit = () => {
      const factor = outer.clientWidth / Math.max(1, inner.offsetWidth);
      if (factor > 0) inner.style.zoom = String(Math.min(1, factor));
    };
    const observer = new ResizeObserver(fit);
    observer.observe(outer);
    fit();
    void document.fonts.ready.then(fit);
    return () => observer.disconnect();
  }, [html]);
  return <span ref={container} className="board-formula">
    <span ref={content} className="board-formula-content" dangerouslySetInnerHTML={{__html:html}}/>
  </span>;
}

const MATH_DELIMITED = /\$\$[\s\S]+?\$\$|\$[^$\n]+\$|\\\([^\n]*?\\\)|\\\[[\s\S]*?\\\]/u;
const MATH_SYMBOL = /[A-Za-z](?:[_^](?:\{[^{}\n]+\}|\\[A-Za-z]+|[A-Za-z0-9]+))+/u;
const MATH_FUNCTION = /[A-Za-z]\([^()\n]*?[_^|\\][^()\n]*?\)/u;
const BOARD_MATH = new RegExp(
  "(" + MATH_DELIMITED.source + "|(?<![\\p{L}\\p{N}_])(?:" + MATH_SYMBOL.source
  + "(?:\\([^()\\n]*\\))?|" + MATH_FUNCTION.source + ")(?![\\p{L}\\p{N}_]))",
  "u",
);

function BoardText({ text }: { text: string }) {
  return <>{text.split(BOARD_MATH).map((part, i) => i % 2 ? <Formula key={i} latex={part}/> : part)}</>;
}

function notationKey(text: string) {
  return text.trim().replace(/^\\[([]|\\[)\]]$/g, "")
    .replace(/\\(?:mathrm|mathsf|mathbf|mathit|operatorname|text|left|right)\b/g, "")
    .replace(/[\s{}$]/g, "");
}

function caption(el: Element) {
  return el.latex && notationKey(el.label) === notationKey(el.latex) ? "" : el.label;
}

function ShapeLabel({el, label}: {el: Element; label: string}) {
  const frame = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  // Inscribed rectangles keep the caption clear of curved and slanted outlines.
  const ellipse = el.kind === "circle" || el.kind === "graph_node";
  const width = el.width * (ellipse ? .76 : el.kind === "diamond" ? .56 : 1);
  const height = el.height * (ellipse ? .6 : el.kind === "diamond" ? .36 : 1);
  useLayoutEffect(() => {
    const outer = frame.current!, inner = content.current!;
    const fit = () => {
      const style = getComputedStyle(outer);
      const available = outer.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
      inner.style.fontSize = "";
      if (inner.offsetHeight <= available) return;
      let min = 0, max = parseFloat(style.fontSize);
      while (max - min > .5) {
        const candidate = (min + max) / 2;
        inner.style.fontSize = `${candidate}px`;
        if (inner.offsetHeight <= available) min = candidate;
        else max = candidate;
      }
      inner.style.fontSize = `${min}px`;
    };
    const observer = new ResizeObserver(fit);
    observer.observe(outer);
    observer.observe(inner);
    fit();
    return () => observer.disconnect();
  }, [label, el.latex]);
  return <foreignObject x={(el.width - width)/2} y={(el.height - height)/2} width={width} height={height}>
    <div className="object-label" ref={frame}>
      <div className="object-label-content" ref={content}>
        {label && <span><BoardText text={label}/></span>}
        {el.latex && <Formula latex={el.latex}/>}
      </div>
    </div>
  </foreignObject>;
}

type MeasureCard = (id: string, height: number) => void;

function LessonPointCard({el, measure}: {el: Element; measure: MeasureCard}) {
  const body = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const content = body.current!;
    const frame = content.parentElement!;
    const readHeight = () => {
      const style = getComputedStyle(frame);
      const space = [style.paddingTop, style.paddingBottom, style.borderTopWidth, style.borderBottomWidth]
        .reduce((sum, size) => sum + parseFloat(size), 0);
      measure(el.id, content.offsetHeight + Math.ceil(space) + 2);
    };
    const observer = new ResizeObserver(readHeight);
    observer.observe(content);
    readHeight();
    return () => observer.disconnect();
  }, [el.id, measure]);
  return <div className="lesson-board-point">
    <div ref={body} className="lesson-point-body">
      <span className="lesson-point-number">{el.number ?? "•"}</span>
      <div className="lesson-point-content">
        {caption(el) && <div><BoardText text={caption(el)}/></div>}
        {el.latex && <Formula latex={el.latex}/>}
      </div>
    </div>
  </div>;
}

function Connector({ el, from, to, elements, focused }: {
  el: Element; from: Element; to: Element; elements: Scene["elements"]; focused: boolean;
}) {
  const cx = from.x + from.width / 2, cy = from.y + from.height / 2;
  const tx = to.x + to.width / 2, ty = to.y + to.height / 2;
  const dx = tx - cx, dy = ty - cy;
  if (!dx && !dy) return null;
  const start = edgeDistance(from, dx, dy), end = edgeDistance(to, dx, dy) + 3 / Math.hypot(dx, dy);
  const horizontal = el.kind === "connector" && Math.abs(dx) > (from.width + to.width) / 2 + 8;
  const sign = Math.sign(dx);
  const x1 = horizontal ? cx + sign * (from.width / 2 - (from.kind === "parallelogram" ? 8 : 0)) : cx + start * dx;
  const x2 = horizontal ? tx - sign * (to.width / 2 + (to.kind === "parallelogram" ? -5 : 3)) : tx - end * dx;
  const y1 = horizontal ? cy : cy + start * dy;
  const y2 = horizontal ? ty : ty - end * dy;
  const middle = (x1 + x2) / 2;
  const returning = el.edge_role === "feedback" || el.edge_role === "reverse";
  let path = horizontal ? `M${x1},${y1} C${middle},${y1} ${middle},${y2} ${x2},${y2}` : `M${x1},${y1} L${x2},${y2}`;
  let labelY = (y1 + y2) / 2;
  if (horizontal && (Math.abs(x2 - x1) > 230 || returning || el.edge_role === "skip")) {
    const obstacles = Object.values(elements).filter(item => item.visible && item.kind !== "group" && !isConnector(item)
      && item.kind !== "lesson_point" && item.kind !== "equation"
      && item.id !== from.id && item.id !== to.id
      && item.x + item.width > Math.min(x1, x2) && item.x < Math.max(x1, x2));
    if (returning || el.edge_role === "skip"
        || obstacles.some(item => item.y + item.height >= Math.min(y1, y2) && item.y <= Math.max(y1, y2))) {
      const above = Math.min(from.y, to.y, ...obstacles.map(item => item.y)) - 26;
      const below = Math.max(from.y + from.height, to.y + to.height,
        ...obstacles.map(item => item.y + item.height)) + 24;
      const distance = (y: number) => Math.abs(y - y1) + Math.abs(y - y2);
      labelY = returning ? below : (distance(above) < distance(below) ? above : below);
      const bend = Math.min(74, Math.abs(x2 - x1) / 2) * sign;
      path = `M${x1},${y1} C${x1+bend/2},${y1} ${x1+bend/2},${labelY} ${x1+bend},${labelY}`
        + ` L${x2-bend},${labelY} C${x2-bend/2},${labelY} ${x2-bend/2},${y2} ${x2},${y2}`;
    }
  }
  const captionHeight = el.latex ? (el.label ? 50 : 36) : 28;
  const captionWidth = horizontal ? Math.min(190, Math.max(76, Math.abs(x2 - x1) - 8)) : 138;
  const captionX = horizontal ? middle - captionWidth / 2 : middle + 10;
  const captionY = returning && horizontal ? labelY + 5
    : labelY - (horizontal ? captionHeight + 4 : captionHeight / 2);
  const dashed = el.edge_role === "skip" || el.edge_role === "feedback" || el.edge_role === "conditioning";
  return <g data-object={el.id} data-kind={el.kind} data-edge-role={el.edge_role ?? undefined}>
    {focused && <path data-narration-focus={el.id} aria-hidden="true" className="narration-edge" d={path} fill="none"/>}
    <path d={path} fill="none" stroke={el.style.stroke} strokeWidth={2.25} markerEnd="url(#arrowhead)"
      strokeDasharray={dashed ? (el.edge_role === "conditioning" ? "3 5" : "7 5") : undefined}/>
    {(el.label || el.latex) && <foreignObject x={captionX} y={captionY} width={captionWidth} height={captionHeight}>
      <div className="edge-caption" style={el.edge_role ? {backgroundColor:el.style.fill} : undefined}>
        {caption(el) && <span><BoardText text={caption(el)}/></span>}
        {el.latex && <Formula latex={el.latex}/>}
      </div>
    </foreignObject>}
  </g>;
}

function ObjectNode({el, elements, focused, measure}: {
  el: Element; elements: Scene["elements"]; focused: boolean; measure: MeasureCard;
}) {
  if (!el.visible) return null;
  if (isConnector(el)) {
    const from = el.source ? elements[el.source] : null, to = el.target ? elements[el.target] : null;
    if (!from?.visible || !to?.visible) return null;
    return <Connector el={el} from={from} to={to} elements={elements} focused={focused}/>;
  }
  let shape;
  const label = caption(el);
  const opts = { fill: el.style.fill, stroke: el.style.stroke, strokeWidth: 1.8 };
  if (el.simulation === "pendulum") shape = <Pendulum el={el}/>;
  else if (["function_plot","scatter_plot","coordinate_system"].includes(el.kind)) shape=<Plot el={el}/>;
  else if (el.kind === "heatmap" || (["matrix","tensor"].includes(el.kind) && el.values.length)) shape=<Grid el={el}/>;
  else if (el.kind === "vector_field") shape=<VectorField el={el}/>;
  else if (el.kind === "equation") {
    const panel = !!(el.label && el.latex);
    shape=<foreignObject width={el.width} height={el.height}>
      <div className={panel ? "board-equation formula-panel" : "board-equation"}
        style={panel ? {background:el.style.fill,borderColor:el.style.stroke} : undefined}>
        {panel && label && <span className="formula-panel-title"><BoardText text={label}/></span>}
        <Formula latex={el.latex || el.label} display={panel}/>
      </div>
    </foreignObject>;
  } else if (el.kind === "lesson_title" || el.kind === "lesson_point") {
    shape=<foreignObject width={el.width} height={el.height}>
      {el.kind === "lesson_title"
        ? <div className="lesson-board-title"><span><BoardText text={label}/></span>{el.latex && <Formula latex={el.latex}/>}</div>
        : <LessonPointCard el={el} measure={measure}/>}
    </foreignObject>;
  } else if (el.kind === "group") {
    shape=<>
      <rect width={el.width} height={el.height} rx={17} {...opts} fillOpacity={.64} strokeOpacity={.55}/>
      <foreignObject x={14} y={7} width={Math.max(1, el.width - 28)} height={30}>
        <div className="board-group-label">{label && <span><BoardText text={label}/></span>}{el.latex && <Formula latex={el.latex}/>}</div>
      </foreignObject>
    </>;
  } else if (["text","legend","annotation"].includes(el.kind)) {
    shape=<foreignObject width={el.width} height={el.height}>
      <div className={`board-label ${el.kind}`}>{label && <span><BoardText text={label}/></span>}
        {el.latex && <Formula latex={el.latex}/>}
      </div>
    </foreignObject>;
  } else {
    shape=<>
      {["circle","graph_node"].includes(el.kind)
        ? <ellipse cx={el.width/2} cy={el.height/2} rx={el.width/2} ry={el.height/2} {...opts}/>
        : el.kind==="arrow" ? <line x1={0} y1={el.height/2} x2={el.width-5} y2={el.height/2}
            stroke={el.style.stroke} strokeWidth={2} markerEnd="url(#arrowhead)"/>
        : el.kind==="diamond" ? <polygon points={`${el.width/2},0 ${el.width},${el.height/2} ${el.width/2},${el.height} 0,${el.height/2}`} {...opts} strokeLinejoin="round"/>
        : el.kind==="parallelogram" ? <polygon points={`18,0 ${el.width},0 ${el.width-18},${el.height} 0,${el.height}`} {...opts} strokeLinejoin="round"/>
        : el.kind==="encoder" || el.kind==="decoder" ? <polygon
            points={el.kind==="encoder" ? `0,0 ${el.width},16 ${el.width},${el.height-16} 0,${el.height}`
              : `0,16 ${el.width},0 ${el.width},${el.height} 0,${el.height-16}`} {...opts} strokeLinejoin="round"/>
        : el.kind==="matrix" ? <g className="symbolic-matrix">
            <rect width={el.width} height={el.height} rx={8} {...opts}/>
            {[1,2,3].map(i => <line key={i} x1={el.width*i/4} x2={el.width*i/4} y2={el.height} stroke={opts.stroke}/>)}
            {[1,2].map(i => <line key={i} y1={el.height*i/3} y2={el.height*i/3} x2={el.width} stroke={opts.stroke}/>)}
          </g>
        : el.kind==="tensor" ? <g>
            <rect x={12} width={Math.max(1,el.width-12)} height={Math.max(1,el.height-12)} rx={9}
              {...opts} fillOpacity={.45}/>
            <rect y={12} width={Math.max(1,el.width-12)} height={Math.max(1,el.height-12)} rx={9} {...opts}/>
          </g>
        : el.kind==="neural_network_layer" ? <g>
            <rect width={el.width} height={el.height} rx={14} {...opts}/>
            {[0,1,2].map(i => <rect key={i} x={el.width*(.065+i*.048)} y={el.height*.24}
              width={el.width*.105} height={el.height*.52} rx={3} {...opts}/>)}
          </g>
        : <rect width={el.width} height={el.height} rx={el.kind==="pill" ? el.height/2 : 11} {...opts}/>}
      {(label || el.latex || el.kind === "image") &&
        <ShapeLabel el={el} label={label || (el.kind === "image" ? "Изображение" : "")}/>}
    </>;
  }
  return <g transform={`translate(${el.x} ${el.y})`} data-object={el.id} data-kind={el.kind}>
    <g className={`${el.highlighted?"highlighted":""} ${el.animation || ""}`}>{shape}</g>
    {focused && <g data-narration-focus={el.id} className="narration-focus" aria-hidden="true">
      {el.kind === "circle" || el.kind === "graph_node"
        ? <ellipse className="narration-outline" cx={el.width/2} cy={el.height/2} rx={el.width/2+7} ry={el.height/2+7}/>
        : <rect className="narration-outline" x={-7} y={-7} width={el.width+14} height={el.height+14} rx={14}/>}
      <circle className="narration-pointer" cx={-7} cy={el.height/2} r={6}/>
    </g>}
  </g>;
}

function fitLessonRows(elements: Scene["elements"], heights: Record<string, number>): Scene["elements"] {
  const rows = new Map<number, {height: number; fitted: number}>();
  const entries = Object.values(elements);
  for (const el of entries) {
    if (!el.visible || el.kind !== "lesson_point") continue;
    const row = rows.get(el.y) ?? {height: 0, fitted: 0};
    row.height = Math.max(row.height, el.height);
    row.fitted = Math.max(row.fitted, el.height, heights[el.id] ?? 0);
    rows.set(el.y, row);
  }
  const growing = [...rows].filter(([, row]) => row.fitted > row.height);
  if (!growing.length) return elements;

  return Object.fromEntries(entries.map(el => {
    const height = el.visible && el.kind === "lesson_point" ? rows.get(el.y)!.fitted : el.height;
    const shift = growing.reduce((sum, [top, row]) =>
      top + row.height <= el.y ? sum + row.fitted - row.height : sum, 0);
    return [el.id, height === el.height && !shift ? el : {...el, height, y:el.y + shift}];
  }));
}

export function Whiteboard({ board, focus, scale, add, disabled, onParameter }: {
  board: Scene; focus: string | null; scale: number; add: () => void; disabled: boolean;
  onParameter: (el: Element, key: string, value: number) => void;
}) {
  const viewport = useRef<HTMLDivElement>(null);
  const [cardHeights, setCardHeights] = useState<Record<string, number>>({});
  const measure: MeasureCard = useCallback((id, height) => {
    setCardHeights(old => old[id] === height ? old : {...old, [id]:height});
  }, []);
  const elements = useMemo(() => fitLessonRows(board.elements, cardHeights), [board.elements, cardHeights]);
  useEffect(() => {
    const container = viewport.current;
    const mark = container?.querySelector("[data-narration-focus]");
    if (!container || !mark) return;
    const bounds = container.getBoundingClientRect();
    const target = mark.getBoundingClientRect();
    const horizontal = target.left < bounds.left || target.right > bounds.right;
    const vertical = target.top < bounds.top || target.bottom > bounds.bottom;
    if (horizontal || vertical) container.scrollBy({
      left: horizontal ? (target.left + target.right - bounds.left - bounds.right) / 2 : 0,
      top: vertical ? (target.top + target.bottom - bounds.top - bounds.bottom) / 2 : 0,
    });
  }, [focus, elements, scale]);
  const entries = Object.values(elements);
  const sim = Object.values(board.elements).find(el=>el.simulation);
  const shapes = entries.filter(el=>el.visible && !isConnector(el));
  const minX = Math.min(0, ...shapes.map(el=>el.x - 24));
  const minY = Math.min(0, ...shapes.map(el=>el.y - 79));
  const maxX = Math.max(960, ...shapes.map(el=>el.x + el.width + 24));
  const maxY = Math.max(650, ...shapes.map(el=>el.y + el.height + 55));
  const width = maxX - minX;
  const lessonScale = shapes.some(el => el.kind === "lesson_point") ? .72 : 0;
  const minWidth = `max(${scale}%, ${width * lessonScale * scale / 100}px)`;
  return <>
    <div className="board-scroll" ref={viewport}>
      {entries.length ? <svg className="scene" viewBox={`${minX} ${minY} ${width} ${maxY-minY}`} aria-label="Объекты учебной доски"
        style={{width:`${scale}%`, minWidth}}>
        <defs><marker id="arrowhead" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
          <path d="M0 0L7 3.5L0 7Z" fill="context-stroke"/>
        </marker></defs>
        {[...entries.filter(e=>e.kind==="group"), ...entries.filter(isConnector),
          ...entries.filter(e=>e.kind!=="group" && !isConnector(e))].map(el => (
          <ObjectNode key={el.id} el={el} elements={elements} focused={el.id === focus} measure={measure}/>
        ))}
      </svg> : <div className="empty-board">
        <div className="empty-orbit" aria-hidden="true">
          <svg viewBox="0 0 100 82"><g fill="none" stroke="currentColor" strokeWidth="1.5">
            <ellipse cx="50" cy="41" rx="35" ry="15" transform="rotate(-28 50 41)"/>
            <ellipse cx="50" cy="41" rx="35" ry="15" transform="rotate(28 50 41)"/>
          </g><circle cx="50" cy="41" r="5" fill="currentColor"/><circle cx="73" cy="21" r="3" fill="currentColor"/></svg>
        </div>
        <h2>Идеи появятся здесь</h2>
        <p>Попросите преподавателя нарисовать схему, формулу или интерактивный график.</p>
        <button className="outline" onClick={add} disabled={disabled}>Добавить синусоиду</button>
      </div>}
    </div>
    {sim && <div className="parameter-dock">
      <div><strong>{sim.label || "Симуляция"}</strong><small>Параметры</small></div>
      <label>Амплитуда <input aria-label="Амплитуда" type="range" min=".1" max="4" step=".1"
        defaultValue={sim.parameters.a ?? 1} key={sim.id + (sim.parameters.a ?? 1)} disabled={disabled}
        onChange={(e)=>onParameter(sim,"a",Number(e.target.value))}/></label>
      <output>{(sim.parameters.a ?? 1).toFixed(1)}</output>
    </div>}
  </>;
}
