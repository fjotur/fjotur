// An answer's Markdown: tables, lists and code, with code shaded in greys only. Loaded apart from the rest of the
// page (Chat.tsx imports it lazily), as it is the page's largest piece.
// A model's raw HTML is never drawn, and its images are not loaded: an image address would make the browser call a
// server the person never chose, so only the image's words are shown.
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";

const components: Components = {
  a: ({ node: _node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  img: ({ alt }) => (alt ? <span className="muted">[{alt}]</span> : null),
};

export default function Markdown({ text }: { text: string }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[[rehypeHighlight, { detect: false }]]} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
}
