// An answer's Markdown: tables, lists and code, with code shaded in greys only. Loaded apart from the rest of the
// page (Chat.tsx imports it lazily), as it is the page's largest piece.
// A model's raw HTML is never drawn, and its images are not loaded: an image address would make the browser call a
// server the person never chose, so only the image's words are shown.
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";

// A line the model breaks by Markdown's own rule comes as <br> with a line end after it. The page draws line ends too
// (.md p in styles.css), so the one after a <br> is taken away, or every such line would have an empty one below it.
interface Node {
  type: string;
  tagName?: string;
  value?: string;
  children?: Node[];
}
function oneBreak() {
  const walk = (node: Node): void => {
    node.children?.forEach((child, i, all) => {
      const before = all[i - 1];
      if (child.type === "text" && before?.tagName === "br") child.value = child.value?.replace(/^\n/, "");
      walk(child);
    });
  };
  return walk;
}

const components: Components = {
  a: ({ node: _node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  img: ({ alt }) => (alt ? <span className="muted">[{alt}]</span> : null),
};

export default function Markdown({ text }: { text: string }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[oneBreak, [rehypeHighlight, { detect: false }]]} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
}
