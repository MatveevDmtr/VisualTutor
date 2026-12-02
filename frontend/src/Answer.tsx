import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

// Keep fenced examples and code spans literal while normalizing LaTeX delimiters.
const mathOrCode = /(\x60{3,}|~{3,})[^\n]*\n[\s\S]*?(?:\n[ \t]*\1[ \t]*(?=\n|$)|$)|(\x60+)[^\n]*?\2|\\\(([\s\S]*?)\\\)|\\\[([\s\S]*?)\\\]|(?<!\\)\$\$([\s\S]*?)\$\$/g;

export function normalizeMath(text: string) {
  return text.replace(mathOrCode, (match, _fence, _code, inline, bracketed, display) => {
    if (inline !== undefined) return "$" + inline.trim() + "$";
    const block = bracketed ?? display;
    return block === undefined ? match : "\n\n$$\n" + block.trim() + "\n$$\n\n";
  });
}

export function Answer({ text }: { text: string }) {
  return <div className="answer">
    <Markdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[[rehypeKatex, { trust: false, maxExpand: 200 }]]}
      skipHtml
      components={{
        img: ({ alt }) => alt ? <span>{alt}</span> : null,
        table: ({ children }) => <div className="answer-table"><table>{children}</table></div>,
      }}
    >
      {normalizeMath(text)}
    </Markdown>
  </div>;
}
