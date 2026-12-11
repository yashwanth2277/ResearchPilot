
import { useEffect, useRef, useState } from 'react'
import './App.css'
import MarkdownRenderer from './MarkdownRenderer'

function Icon({ name, size = 18 }) {
  const paths = {
    home: (
      <>
        <path d="m3 10 9-7 9 7" />
        <path d="M5 9v11h14V9" />
        <path d="M9 20v-6h6v6" />
      </>
    ),
    document: (
      <>
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
        <path d="M14 2v6h6" />
        <path d="M8 13h8M8 17h8" />
      </>
    ),
    history: (
      <>
        <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
        <path d="M3 3v5h5" />
        <path d="M12 7v5l3 2" />
      </>
    ),
    search: (
      <>
        <circle cx="11" cy="11" r="7" />
        <path d="m20 20-4-4" />
      </>
    ),
    spark: (
      <>
        <path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" />
        <path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z" />
      </>
    ),
    report: (
      <>
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
        <path d="M14 2v6h6" />
        <path d="M8 13h8M8 17h8" />
      </>
    ),
    arrow: (
      <>
        <path d="M5 12h14" />
        <path d="m13 6 6 6-6 6" />
      </>
    ),
    plus: (
      <>
        <path d="M12 5v14M5 12h14" />
      </>
    ),
    clock: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 7v5l3 2" />
      </>
    ),
    paperclip: (
      <path d="m21.4 11.1-8.5 8.5a5 5 0 0 1-7.1-7.1l9.2-9.2a3.5 3.5 0 0 1 5 5L10.8 17.5a2 2 0 0 1-2.8-2.8l8.5-8.5" />
    ),
    sun: (
      <>
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
      </>
    ),
    moon: (
      <path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13z" />
    ),
    trash: (
      <>
        <path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" />
        <path d="M10 10v6M14 10v6" />
      </>
    ),
    back: (
      <>
        <path d="M19 12H5" />
        <path d="m12 19-7-7 7-7" />
      </>
    ),
  }

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {paths[name]}
    </svg>
  )
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options)

  if (response.status === 204) {
    return null
  }

  const data = await response.json().catch(() => ({}))

  if (!response.ok) {
    throw new Error(
      data.detail || `Request failed (${response.status})`
    )
  }

  return data
}

function formatDate(value) {
  if (!value) return ''

  const date = new Date(value)

  if (Number.isNaN(date.getTime())) return ''

  return date.toLocaleString()
}

function formatFileSize(bytes) {
  if (!bytes) return '0 B'

  if (bytes < 1024) {
    return `${bytes} B`
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function App() {
  const [question, setQuestion] = useState('')
  const [includeWeb, setIncludeWeb] = useState(true)

  const [darkMode, setDarkMode] = useState(() => {
    try {
      const savedTheme = localStorage.getItem('researchpilot-theme')
      return savedTheme ? savedTheme === 'dark' : true
    } catch {
      return true
    }
  })

  const [page, setPage] = useState('research')

  const [isResearching, setIsResearching] = useState(false)
  const [researchError, setResearchError] = useState('')
  const [researchResult, setResearchResult] = useState(null)

  const [researchRuns, setResearchRuns] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)

  const [documents, setDocuments] = useState([])
  const [documentsLoading, setDocumentsLoading] = useState(false)
  const [documentError, setDocumentError] = useState('')
  const [selectedDocument, setSelectedDocument] = useState(null)
  const [deletingDocument, setDeletingDocument] = useState(null)
  const [deleteLoading, setDeleteLoading] = useState(false)
  const [uploading, setUploading] = useState(false)

  const [report, setReport] = useState(null)
  const [reportLoading, setReportLoading] = useState(false)

  const [evidenceView, setEvidenceView] = useState(false)

  const fileInputRef = useRef(null)
  const questionInputRef = useRef(null)

  function handlePointerMove(event) {
    if (event.pointerType !== 'mouse') return

    const shell = event.currentTarget
    const rect = shell.getBoundingClientRect()

    shell.style.setProperty(
      '--mouse-x',
      `${event.clientX - rect.left}px`
    )

    shell.style.setProperty(
      '--mouse-y',
      `${event.clientY - rect.top}px`
    )

    shell.style.setProperty('--mouse-glow-opacity', '1')
  }

  function handlePointerLeave(event) {
    event.currentTarget.style.setProperty(
      '--mouse-glow-opacity',
      '0'
    )
  }

  useEffect(() => {
    try {
      localStorage.setItem(
        'researchpilot-theme',
        darkMode ? 'dark' : 'light'
      )
    } catch {
      // Theme still works for the current session.
    }
  }, [darkMode])

  useEffect(() => {
    loadHistory()
  }, [])

  useEffect(() => {
    if (page === 'documents') {
      loadDocuments()
    }

    if (page === 'history') {
      loadHistory()
    }
  }, [page])

  // Close the delete modal with Escape.
  useEffect(() => {
    if (!deletingDocument) return

    function handleEscape(event) {
      if (event.key === 'Escape' && !deleteLoading) {
        setDeletingDocument(null)
      }
    }

    window.addEventListener('keydown', handleEscape)

    return () => {
      window.removeEventListener('keydown', handleEscape)
    }
  }, [deletingDocument, deleteLoading])

  async function loadHistory() {
    setHistoryLoading(true)

    try {
      const runs = await fetchJson('/api/research/')
      setResearchRuns(Array.isArray(runs) ? runs : [])
    } catch (error) {
      setResearchError(error.message)
    } finally {
      setHistoryLoading(false)
    }
  }

  async function loadDocuments() {
    setDocumentsLoading(true)
    setDocumentError('')

    try {
      const data = await fetchJson('/api/documents/')
      setDocuments(Array.isArray(data) ? data : [])
    } catch (error) {
      setDocumentError(error.message)
    } finally {
      setDocumentsLoading(false)
    }
  }

  async function runResearch(researchQuestion, webEnabled) {
    const trimmedQuestion = researchQuestion.trim()

    if (!trimmedQuestion || isResearching) return

    setQuestion(trimmedQuestion)
    setIncludeWeb(webEnabled)
    setIsResearching(true)
    setResearchError('')
    setResearchResult(null)
    setReport(null)
    setEvidenceView(false)
    setPage('research')

    try {
      const createdRun = await fetchJson('/api/research/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: trimmedQuestion,
        }),
      })

      const result = await fetchJson(
        `/api/research/${createdRun.id}/execute`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            include_web: webEnabled,
          }),
        }
      )

      if (result.status === 'failed') {
        throw new Error(
          result.error_message || 'Research execution failed.'
        )
      }

      setResearchResult(result)
      await loadHistory()
    } catch (error) {
      setResearchError(
        error.message || 'Research failed. Please try again.'
      )
      await loadHistory()
    } finally {
      setIsResearching(false)
    }
  }

  function handleSubmit(event) {
    event.preventDefault()
    runResearch(question, includeWeb)
  }

  function startNewResearch() {
    setPage('research')
    setQuestion('')
    setResearchError('')
    setResearchResult(null)
    setReport(null)
    setEvidenceView(false)

    window.setTimeout(() => {
      questionInputRef.current?.focus()
    }, 0)
  }

  function exploreSources() {
    if (!question.trim()) {
      setResearchError('Enter a research question first.')
      questionInputRef.current?.focus()
      return
    }

    runResearch(question, true)
  }

  function analyzeEvidence() {
    if (!researchResult?.answer) {
      setResearchError(
        'Complete a research run before analyzing its evidence.'
      )
      return
    }

    setEvidenceView(true)
    setReport(null)
    setPage('research')
  }

  async function buildReport() {
    if (!researchResult?.answer) {
      setResearchError('Complete research before building a report.')
      return
    }

    const sources = Array.isArray(researchResult.sources)
      ? researchResult.sources
      : []

    if (sources.length === 0) {
      setResearchError(
        'This research run has no sources to build a report from.'
      )
      return
    }

    setReportLoading(true)
    setResearchError('')
    setReport(null)
    setEvidenceView(false)

    try {
      const result = await fetchJson('/api/research/report', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: researchResult.question,
          answer: researchResult.answer,
          sources,
        }),
      })

      setReport(result)
    } catch (error) {
      setResearchError(error.message)
    } finally {
      setReportLoading(false)
    }
  }

  async function openResearchRun(run) {
    setResearchError('')
    setReport(null)
    setEvidenceView(false)
    setPage('research')

    try {
      const result = await fetchJson(`/api/research/${run.id}`)

      setResearchResult(result)
      setQuestion(result.question || '')
      setIncludeWeb(false)
    } catch (error) {
      setResearchError(error.message)
    }
  }

  async function uploadDocument(event) {
    const file = event.target.files?.[0]

    event.target.value = ''

    if (!file) return

    if (file.size > 20 * 1024 * 1024) {
      setDocumentError('The file exceeds the 20 MB limit.')
      return
    }

    const formData = new FormData()
    formData.append('file', file)

    setUploading(true)
    setDocumentError('')

    try {
      await fetchJson('/api/documents/upload', {
        method: 'POST',
        body: formData,
      })

      await loadDocuments()
    } catch (error) {
      setDocumentError(error.message)
    } finally {
      setUploading(false)
    }
  }

  async function openDocument(document) {
    setDocumentError('')

    try {
      const details = await fetchJson(
        `/api/documents/${document.id}`
      )

      setSelectedDocument(details)
    } catch (error) {
      setDocumentError(error.message)
    }
  }

  // Open the custom confirmation modal.
  function deleteDocument(document) {
    setDeletingDocument(document)
  }

  // Perform deletion only after the user confirms.
  async function confirmDeleteDocument() {
    if (!deletingDocument || deleteLoading) return

    setDeleteLoading(true)
    setDocumentError('')

    try {
      await fetchJson(`/api/documents/${deletingDocument.id}`, {
        method: 'DELETE',
      })

      if (selectedDocument?.id === deletingDocument.id) {
        setSelectedDocument(null)
      }

      setDeletingDocument(null)
      await loadDocuments()
    } catch (error) {
      setDocumentError(error.message)
    } finally {
      setDeleteLoading(false)
    }
  }

  function getSourceTitle(source, index) {
    return (
      source.title ||
      source.filename ||
      source.name ||
      source.source ||
      source.url ||
      `Source ${index + 1}`
    )
  }

  function getSourceUrl(source) {
    return (
      source.url ||
      source.source_url ||
      source.link ||
      source.metadata?.url ||
      null
    )
  }

  const pageTitle = {
    research: 'Research',
    documents: 'Documents',
    history: 'History',
  }[page] || 'Research'

  return (
    <div
      className={`app-shell ${darkMode ? 'dark-theme' : 'light-theme'}`}
      onPointerMove={handlePointerMove}
      onPointerLeave={handlePointerLeave}
    >
      <div className="cursor-glow" aria-hidden="true" />

      <input
        ref={fileInputRef}
        type="file"
        hidden
        onChange={uploadDocument}
      />

      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">R</div>
          <span>ResearchPilot</span>
        </div>

        <button
          className="new-research-button"
          type="button"
          onClick={startNewResearch}
        >
          <Icon name="plus" size={17} />
          <span>New research</span>
        </button>

        <nav className="sidebar-nav">
          <p className="nav-label">WORKSPACE</p>

          <button
            className={`nav-item ${page === 'research' ? 'active' : ''}`}
            type="button"
            onClick={() => setPage('research')}
          >
            <Icon name="home" />
            <span>Research</span>
          </button>

          <button
            className={`nav-item ${page === 'documents' ? 'active' : ''}`}
            type="button"
            onClick={() => {
              setSelectedDocument(null)
              setPage('documents')
            }}
          >
            <Icon name="document" />
            <span>Documents</span>
          </button>

          <button
            className={`nav-item ${page === 'history' ? 'active' : ''}`}
            type="button"
            onClick={() => setPage('history')}
          >
            <Icon name="history" />
            <span>History</span>
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="workspace-status">
            <span className="status-dot" />
            <div>
              <strong>Research workspace</strong>
              <span>AI-powered research</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <span className="breadcrumb-divider">/</span>
            <strong>{pageTitle}</strong>
          </div>

          <div className="topbar-right">
            <div className="api-status">
              <span className="status-dot" />
              <span>API connected</span>
            </div>

            <button
              className="theme-toggle"
              type="button"
              aria-label={
                darkMode
                  ? 'Switch to light mode'
                  : 'Switch to dark mode'
              }
              onClick={() => setDarkMode((current) => !current)}
            >
              <Icon name={darkMode ? 'sun' : 'moon'} size={17} />
            </button>

            <div className="avatar">RP</div>
          </div>
        </header>

        <div className="page-content">
          {page === 'research' && (
            <>
              <section className="welcome-section">
                <div className="eyebrow">YOUR RESEARCH WORKSPACE</div>
                <h1>What are we researching today?</h1>
                <p>
                  Ask a question, explore sources, and turn information
                  into structured research.
                </p>
              </section>

              <form className="research-form" onSubmit={handleSubmit}>
                <label htmlFor="research-question">
                  Research question
                </label>

                <div className="question-input-wrap">
                  <textarea
                    ref={questionInputRef}
                    id="research-question"
                    value={question}
                    onChange={(event) => setQuestion(event.target.value)}
                    onKeyDown={(event) => {
                      if (
                        event.key === 'Enter' &&
                        !event.shiftKey &&
                        !event.nativeEvent.isComposing
                      ) {
                        event.preventDefault()
                        event.currentTarget.form?.requestSubmit()
                      }
                    }}
                    placeholder="Enter your research question..."
                    rows={3}
                    disabled={isResearching}
                  />

                  <button
                    className="attach-button"
                    type="button"
                    aria-label="Attach a document"
                    title="Upload a document"
                    disabled={isResearching || uploading}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Icon name="paperclip" size={16} />
                  </button>
                </div>

                <div className="research-form-footer">
                  <label className="web-research-toggle">
                    <input
                      type="checkbox"
                      checked={includeWeb}
                      onChange={(event) =>
                        setIncludeWeb(event.target.checked)
                      }
                      disabled={isResearching}
                    />
                    <span className="toggle-track">
                      <span className="toggle-thumb" />
                    </span>
                    <span>Include web research</span>
                  </label>

                  <button
                    className="start-research-button"
                    type="submit"
                    disabled={!question.trim() || isResearching}
                  >
                    <span>
                      {isResearching
                        ? 'Researching...'
                        : 'Start research'}
                    </span>
                    <Icon name="arrow" size={16} />
                  </button>
                </div>
              </form>

              {uploading && (
                <p role="status">
                  Uploading and processing document...
                </p>
              )}

              {researchError && (
                <section className="research-error" role="alert">
                  <strong>Notice</strong>
                  <p>{researchError}</p>
                </section>
              )}

              {isResearching && (
                <section className="research-loading" aria-live="polite">
                  <div className="loading-indicator" />
                  <div>
                    <h3>Researching your question...</h3>
                    <p>
                      Gathering information and analyzing the available
                      evidence. This may take a little while.
                    </p>
                  </div>
                </section>
              )}

              {researchResult && (
                <section className="research-result">
                  <div className="result-header">
                    <div>
                      <div className="eyebrow">RESEARCH RESULT</div>
                      <h2>{researchResult.question}</h2>
                    </div>

                    <span className="result-status">
                      {researchResult.status}
                    </span>
                  </div>

                  <div className="result-answer">
                    {researchResult.answer ? (
                      <MarkdownRenderer
                        content={researchResult.answer}
                      />
                    ) : (
                      <p>No answer was returned for this research run.</p>
                    )}
                  </div>

                  {Array.isArray(researchResult.sources) &&
                    researchResult.sources.length > 0 && (
                      <div className="result-sources">
                        <h3>
                          Sources ({researchResult.sources.length})
                        </h3>

                        <ul>
                          {researchResult.sources.map((source, index) => {
                            const title = getSourceTitle(source, index)
                            const url = getSourceUrl(source)

                            return (
                              <li key={source.id || url || index}>
                                {url ? (
                                  <a
                                    href={url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                  >
                                    {title}
                                  </a>
                                ) : (
                                  <span>{title}</span>
                                )}
                              </li>
                            )
                          })}
                        </ul>
                      </div>
                    )}
                </section>
              )}

              {evidenceView && researchResult && (
                <section className="research-result">
                  <div className="result-header">
                    <div>
                      <div className="eyebrow">EVIDENCE REVIEW</div>
                      <h2>Evidence for this research</h2>
                    </div>

                    <button
                      className="text-button"
                      type="button"
                      onClick={() => setEvidenceView(false)}
                    >
                      Close
                    </button>
                  </div>

                  <p>
                    Review the sources returned for this answer. This view
                    displays the evidence available in the saved research
                    run; it does not perform a separate LLM verification.
                  </p>

                  {(researchResult.sources || []).map((source, index) => (
                    <article key={source.id || index}>
                      <h3>{getSourceTitle(source, index)}</h3>

                      {getSourceUrl(source) && (
                        <p>
                          <a
                            href={getSourceUrl(source)}
                            target="_blank"
                            rel="noopener noreferrer"
                          >
                            Open source
                          </a>
                        </p>
                      )}

                      <p>{source.text || source.extracted_text || ''}</p>
                    </article>
                  ))}
                </section>
              )}

              {reportLoading && (
                <section className="research-loading" aria-live="polite">
                  <div className="loading-indicator" />
                  <div>
                    <h3>Building your report...</h3>
                    <p>Organizing the research into a structured report.</p>
                  </div>
                </section>
              )}

              {report && (
                <section className="research-result">
                  <div className="eyebrow">STRUCTURED REPORT</div>
                  <h2>{report.title}</h2>

                  <h3>Executive summary</h3>
                  <MarkdownRenderer content={report.executive_summary} />

                  {(report.sections || []).map((section, index) => (
                    <article key={index}>
                      <h3>{section.heading}</h3>
                      <MarkdownRenderer content={section.content} />
                    </article>
                  ))}

                  <h3>Conclusion</h3>
                  <MarkdownRenderer content={report.conclusion} />

                  {report.limitations?.length > 0 && (
                    <>
                      <h3>Limitations</h3>
                      <ul>
                        {report.limitations.map((item, index) => (
                          <li key={index}>{item}</li>
                        ))}
                      </ul>
                    </>
                  )}
                </section>
              )}

              <section
                className="feature-grid"
                aria-label="Research capabilities"
              >
                <button
                  className="feature-card"
                  type="button"
                  onClick={exploreSources}
                  disabled={isResearching}
                >
                  <div className="feature-icon coral">
                    <Icon name="search" size={19} />
                  </div>
                  <h3>Explore sources</h3>
                  <p>Find relevant information from trusted sources.</p>
                </button>

                <button
                  className="feature-card"
                  type="button"
                  onClick={analyzeEvidence}
                  disabled={!researchResult?.answer}
                >
                  <div className="feature-icon coral">
                    <Icon name="spark" size={19} />
                  </div>
                  <h3>Analyze evidence</h3>
                  <p>Review sources and evidence for this answer.</p>
                </button>

                <button
                  className="feature-card"
                  type="button"
                  onClick={buildReport}
                  disabled={
                    !researchResult?.answer ||
                    reportLoading ||
                    isResearching
                  }
                >
                  <div className="feature-icon coral">
                    <Icon name="report" size={19} />
                  </div>
                  <h3>Build reports</h3>
                  <p>Create a structured report from your research.</p>
                </button>
              </section>

              <section className="recent-section">
                <div className="section-heading">
                  <div>
                    <h2>Recent research</h2>
                    <p>Your research sessions will appear here.</p>
                  </div>

                  <button
                    className="text-button"
                    type="button"
                    onClick={() => setPage('history')}
                  >
                    <span>View all</span>
                    <Icon name="arrow" size={15} />
                  </button>
                </div>

                {researchRuns.length === 0 ? (
                  <div className="empty-state">
                    <div className="empty-state-icon">
                      <Icon name="clock" size={23} />
                    </div>
                    <div>
                      <h3>No research sessions yet</h3>
                      <p>
                        Start your first research question to see it here.
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="research-list">
                    {researchRuns.slice(0, 3).map((run) => (
                      <button
                        className="research-list-item"
                        type="button"
                        key={run.id}
                        onClick={() => openResearchRun(run)}
                      >
                        <div>
                          <strong>{run.question}</strong>
                          <p>
                            {formatDate(run.created_at)} · {run.status}
                          </p>
                        </div>
                        <Icon name="arrow" size={16} />
                      </button>
                    ))}
                  </div>
                )}
              </section>
            </>
          )}

          {page === 'history' && (
            <section className="library-page">
              <div className="welcome-section">
                <div className="eyebrow">WORKSPACE</div>
                <h1>Research history</h1>
                <p>Open a previous research session.</p>
              </div>

              {historyLoading && <p>Loading research history...</p>}

              {researchError && (
                <section className="research-error" role="alert">
                  <p>{researchError}</p>
                </section>
              )}

              {!historyLoading && researchRuns.length === 0 && (
                <div className="empty-state">
                  <Icon name="clock" size={23} />
                  <div>
                    <h3>No research history yet</h3>
                    <p>Your completed research sessions will appear here.</p>
                  </div>
                </div>
              )}

              <div className="research-list">
                {researchRuns.map((run) => (
                  <button
                    className="research-list-item"
                    type="button"
                    key={run.id}
                    onClick={() => openResearchRun(run)}
                  >
                    <div>
                      <strong>{run.question}</strong>
                      <p>
                        {formatDate(run.created_at)} · {run.status}
                      </p>
                    </div>
                    <Icon name="arrow" size={16} />
                  </button>
                ))}
              </div>
            </section>
          )}

          {page === 'documents' && (
            <section className="library-page">
              <div className="welcome-section">
                <div className="eyebrow">WORKSPACE</div>
                <h1>Your documents</h1>
                <p>Upload and manage documents used for research.</p>
              </div>

              <div className="document-toolbar">
                <button
                  className="start-research-button"
                  type="button"
                  disabled={uploading}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Icon name="plus" size={16} />
                  <span>
                    {uploading ? 'Uploading...' : 'Upload document'}
                  </span>
                </button>
              </div>

              {uploading && (
                <p role="status">
                  Uploading and processing document...
                </p>
              )}

              {documentError && (
                <section className="research-error" role="alert">
                  <p>{documentError}</p>
                </section>
              )}

              {documentsLoading && <p>Loading documents...</p>}

              {!documentsLoading && documents.length === 0 && (
                <div className="empty-state">
                  <Icon name="document" size={23} />
                  <div>
                    <h3>No documents uploaded</h3>
                    <p>
                      Upload a PDF or another supported document to begin.
                    </p>
                  </div>
                </div>
              )}

              <div className="document-list">
                {documents.map((document) => (
                  <div className="document-list-item" key={document.id}>
                    <button
                      className="document-open-button"
                      type="button"
                      onClick={() => openDocument(document)}
                    >
                      <Icon name="document" size={20} />
                      <span>
                        <strong>{document.filename}</strong>
                        <small>
                          {formatFileSize(document.file_size)} · {document.status}
                        </small>
                      </span>
                    </button>

                    <button
                      className="theme-toggle"
                      type="button"
                      aria-label={`Delete ${document.filename}`}
                      title="Delete document"
                      onClick={() => deleteDocument(document)}
                    >
                      <Icon name="trash" size={16} />
                    </button>
                  </div>
                ))}
              </div>

              {selectedDocument && (
                <section className="research-result">
                  <div className="result-header">
                    <div>
                      <div className="eyebrow">DOCUMENT</div>
                      <h2>{selectedDocument.filename}</h2>
                    </div>

                    <button
                      className="text-button"
                      type="button"
                      onClick={() => setSelectedDocument(null)}
                    >
                      Close
                    </button>
                  </div>

                  <p>
                    Status: {selectedDocument.status} ·{' '}
                    {formatFileSize(selectedDocument.file_size)}
                  </p>

                  <pre className="document-text">
                    {selectedDocument.extracted_text ||
                      'No extracted text is available.'}
                  </pre>
                </section>
              )}
            </section>
          )}
        </div>

        {/* Custom delete confirmation modal */}
        {deletingDocument && (
          <div
            className="delete-modal-overlay"
            onMouseDown={(event) => {
              if (
                event.target === event.currentTarget &&
                !deleteLoading
              ) {
                setDeletingDocument(null)
              }
            }}
          >
            <section
              className="delete-modal"
              role="alertdialog"
              aria-modal="true"
              aria-labelledby="delete-modal-title"
              aria-describedby="delete-modal-description"
            >
              <div className="delete-modal-icon">
                <Icon name="trash" size={25} />
              </div>

              <h2 id="delete-modal-title">Delete document?</h2>

              <p id="delete-modal-description">
                Are you sure you want to delete
                <strong> {deletingDocument.filename}</strong>?
                This will also remove its stored document chunks.
              </p>

              <div className="delete-modal-actions">
                <button
                  type="button"
                  className="delete-cancel-button"
                  disabled={deleteLoading}
                  onClick={() => setDeletingDocument(null)}
                >
                  Cancel
                </button>

                <button
                  type="button"
                  className="delete-confirm-button"
                  disabled={deleteLoading}
                  onClick={confirmDeleteDocument}
                >
                  {deleteLoading ? 'Deleting...' : 'Delete document'}
                </button>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  )
}

export default App
