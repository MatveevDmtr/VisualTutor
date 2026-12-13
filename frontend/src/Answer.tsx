import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

// Keep fenced examples and code spans literal while normalizing LaTeX delimiters.
const explicitMathOrCode = /(\x60{3,}|~{3,})[^\n]*\n[\s\S]*?(?:\n[ \t]*\1[ \t]*(?=\n|$)|$)|(\x60+)[^\n]*?\2|\\\(([\s\S]*?)\\\)|\\\[([\s\S]*?)\\\]|(?<!\\)\$\$([\s\S]*?)\$\$/gu;
const bareSymbol = /(?<![\p{L}\p{N}_\\])((?:[A-Za-z]|\\[A-Za-z]+)(?:[_^](?:\{[^{}\n]+\}|\\[A-Za-z]+|[A-Za-z0-9]+))+)(?![\p{L}\p{N}_])/u;
const transcriptMath = new RegExp(
  explicitMathOrCode.source + String.raw`|(?<!\\)\$[^$\n]+\$|https?://[^\s<>]+|` + bareSymbol.source, "gu",
);
const greekIndex = /^(alpha|beta|gamma|delta|epsilon|theta|lambda|mu|sigma|tau|phi|psi|omega)$/;

export function normalizeMath(text: string, transcript = false) {
  return text.replace(transcript ? transcriptMath : explicitMathOrCode, (match, _fence, _code, inline, bracketed, display, bare) => {
    if (inline !== undefined) return "$" + inline.trim() + "$";
    if (typeof bare === "string") {
      const latex = bare.replace(/([_^])([A-Za-z0-9]{2,})/g, (_: string, op: string, index: string) =>
        op + "{" + (greekIndex.test(index) ? "\\" + index : index) + "}",
      );
      return "$" + latex + "$";
    }
    const block = bracketed ?? display;
    return block === undefined ? match : "\n\n$$\n" + block.trim() + "\n$$\n\n";
  });
}

export function Answer({ text, transcript = false }: { text: string; transcript?: boolean }) {
  return <div className={transcript ? "answer transcript" : "answer"}>
    <Markdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[[rehypeKatex, { trust: false, maxExpand: 200 }]]}
      skipHtml
      components={{
        img: ({ alt }) => alt ? <span>{alt}</span> : null,
        table: ({ children }) => <div className="answer-table"><table>{children}</table></div>,
      }}
    >
      {normalizeMath(text, transcript)}
    </Markdown>
  </div>;
}
