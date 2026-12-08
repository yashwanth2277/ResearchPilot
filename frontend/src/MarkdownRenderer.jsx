
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './MarkdownRenderer.css'

function normalizeMarkdown(content) {
  if (!content) return ''

  return content
    // Remove unnecessary escaping before Markdown characters.
    .replace(/\\([*_`~[\]()#+|>-])/g, '$1')
    // Convert escaped or literal HTML line breaks into newlines.
    .replace(/\\?<br\s*\/?>/gi, '\n')
    // Convert [Source 1] references into navigable citation links.
    .replace(/\[Source\s*(\d+)\]/gi, (_, number) => {
      return `[${number}](#source-${number})`
    })
}

function MarkdownRenderer({ content }) {
  const markdown = normalizeMarkdown(content)

  return (
    <div className="markdown-content">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children, title }) => {
            const isCitation = href?.startsWith('#source-')

            return (
              <a
                href={href}
                title={title}
                className={isCitation ? 'citation-link' : undefined}
                target={isCitation ? undefined : '_blank'}
                rel={isCitation ? undefined : 'noopener noreferrer'}
                aria-label={
                  isCitation
                    ? `Go to source ${href.replace('#source-', '')}`
                    : undefined
                }
              >
                {isCitation ? (
                  <sup className="citation-number">{children}</sup>
                ) : (
                  children
                )}
              </a>
            )
          },
        }}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  )
}

export default MarkdownRenderer
