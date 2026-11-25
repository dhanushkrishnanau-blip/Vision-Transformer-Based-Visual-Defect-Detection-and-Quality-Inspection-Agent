import { useEffect, useMemo, useRef, useState } from 'react'
import {
  getHealth,
  getInspections,
  getInspection,
  getOverview,
  getReport,
  getReportInfo,
  getReviews,
  getTickets,
  inspectLiveFrame,
  resolveReview,
  uploadInspection,
  updateTicket,
} from './api.js'
import './styles.css'

const pages = ['Overview', 'Inspections', 'Live Inspection', 'Tickets', 'Review queue', 'Reports']
const decisions = ['normal', 'uncertain', 'defect']
const statuses = ['open', 'in_progress', 'closed']

function ErrorMessage({ message, onRetry }) {
  if (!message) return null
  return (
    <div className="notice error" role="alert">
      <span>{message}</span>
      {onRetry && <button className="button secondary" onClick={onRetry}>Try again</button>}
    </div>
  )
}

function Loading() {
  return <p className="muted" role="status">Loading dashboard data…</p>
}

function Empty({ children }) {
  return <p className="empty">{children}</p>
}

function StatusBadge({ value }) {
  return <span className={`badge ${value || 'unknown'}`}>{String(value || 'unknown').replace('_', ' ')}</span>
}

function DataTable({ headers, children }) {
  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{headers.map((header) => <th key={header}>{header}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  )
}

function RoiSelector({ src, box, onChange, interactive = false, alt }) {
  const startRef = useRef(null)
  const [draft, setDraft] = useState(null)

  function pointFromEvent(event) {
    const bounds = event.currentTarget.getBoundingClientRect()
    return {
      x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    }
  }

  function rectangle(start, end) {
    return {
      x1: Math.min(start.x, end.x),
      y1: Math.min(start.y, end.y),
      x2: Math.max(start.x, end.x),
      y2: Math.max(start.y, end.y),
    }
  }

  function startSelection(event) {
    if (!interactive) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    startRef.current = pointFromEvent(event)
    setDraft(rectangle(startRef.current, startRef.current))
  }

  function updateSelection(event) {
    if (!startRef.current) return
    setDraft(rectangle(startRef.current, pointFromEvent(event)))
  }

  function finishSelection(event) {
    if (!startRef.current) return
    const selected = rectangle(startRef.current, pointFromEvent(event))
    startRef.current = null
    setDraft(null)
    if (selected.x2 - selected.x1 >= 0.02 && selected.y2 - selected.y1 >= 0.02) {
      onChange(selected)
    }
  }

  const visibleBox = draft || box
  return (
    <div
      className={`roi-selector-stage ${interactive ? 'selecting' : ''}`}
      onPointerDown={startSelection}
      onPointerMove={updateSelection}
      onPointerUp={finishSelection}
      style={{ touchAction: interactive ? 'none' : 'auto' }}
    >
      <img src={src} alt={alt} draggable="false" />
      {visibleBox && (
        <svg className="roi-selection" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
          <rect
            x={visibleBox.x1}
            y={visibleBox.y1}
            width={visibleBox.x2 - visibleBox.x1}
            height={visibleBox.y2 - visibleBox.y1}
          />
        </svg>
      )}
    </div>
  )
}

function Dashboard() {
  const [page, setPage] = useState('Overview')
  const [health, setHealth] = useState(null)
  const [overview, setOverview] = useState(null)
  const [error, setError] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)
  const [inspectionFilter, setInspectionFilter] = useState('all')
  const [selectedInspection, setSelectedInspection] = useState(null)
  const [ticketFilters, setTicketFilters] = useState({ status: 'all', severity: 'all', defect_type: 'all' })
  const [selectedReportId, setSelectedReportId] = useState('')

  const refresh = () => setRefreshKey((key) => key + 1)

  useEffect(() => {
    let active = true
    async function loadHeader() {
      try {
        const [healthData, overviewData] = await Promise.all([getHealth(), getOverview()])
        if (active) {
          setHealth(healthData)
          setOverview(overviewData)
          setError('')
        }
      } catch (requestError) {
        if (active) setError(requestError.message)
      }
    }
    loadHeader()
    return () => { active = false }
  }, [refreshKey])

  const openReport = (ticketId) => {
    setSelectedReportId(String(ticketId))
    setPage('Reports')
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); setPage('Overview') }}>
          <span className="brand-mark" aria-hidden="true">I</span>
          <span><strong>InspectAI</strong><small>Quality inspection</small></span>
        </a>
        <nav aria-label="Dashboard pages">
          {pages.map((item) => (
            <button
              key={item}
              className={`nav-item ${page === item ? 'active' : ''}`}
              aria-current={page === item ? 'page' : undefined}
              onClick={() => setPage(item)}
            >
              <span className="nav-indicator" aria-hidden="true" />
              {item}
              {item === 'Review queue' && overview?.pending_reviews > 0 && (
                <span className="nav-count">{overview.pending_reviews}</span>
              )}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">Project 12 · Industrial inspection</div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div><p className="eyebrow">QUALITY OPERATIONS</p><h1>{page}</h1></div>
          <div className="connection-state">
            <span className={`connection-dot ${health ? 'connected' : ''}`} />
            {health ? (health.offline ? 'Offline demo' : 'Backend connected') : 'Connecting'}
          </div>
        </header>

        {health?.offline && (
          <div className="offline-banner" role="status">
            Offline mode is active. Changes are temporary and are not saved to Supabase.
          </div>
        )}
        <ErrorMessage message={error} onRetry={refresh} />

        {page === 'Overview' && (
          <OverviewPage overview={overview} loading={!overview && !error} />
        )}
        {page === 'Inspections' && (
          <InspectionsPage
            filter={inspectionFilter}
            setFilter={setInspectionFilter}
            selectedId={selectedInspection}
            setSelectedId={setSelectedInspection}
            setError={setError}
          />
        )}
        {page === 'Live Inspection' && (
          <LiveInspectionPage refresh={refresh} />
        )}
        {page === 'Tickets' && (
          <TicketsPage
            filters={ticketFilters}
            setFilters={setTicketFilters}
            setError={setError}
            onReport={openReport}
            refresh={refresh}
          />
        )}
        {page === 'Review queue' && (
          <ReviewPage
            setError={setError}
            refresh={refresh}
          />
        )}
        {page === 'Reports' && (
          <ReportsPage
            selectedId={selectedReportId}
            setSelectedId={setSelectedReportId}
            setError={setError}
          />
        )}
      </main>
    </div>
  )
}

function LiveInspectionPage({ refresh }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)
  const requestRef = useRef(null)
  const busyRef = useRef(false)
  const inspectionActiveRef = useRef(false)
  const pausedRef = useRef(false)
  const mountedRef = useRef(false)
  const latestFrameRef = useRef(null)
  const previewUrlRef = useRef('')
  const defectCooldownRef = useRef(0)
  const [cameraDevices, setCameraDevices] = useState([])
  const [selectedDeviceId, setSelectedDeviceId] = useState('')
  const [detector, setDetector] = useState('roboflow')
  const [intervalMs, setIntervalMs] = useState(2000)
  const [cameraActive, setCameraActive] = useState(false)
  const [startingCamera, setStartingCamera] = useState(false)
  const [inspectionActive, setInspectionActive] = useState(false)
  const [paused, setPaused] = useState(false)
  const [frameBusy, setFrameBusy] = useState(false)
  const [saving, setSaving] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [status, setStatus] = useState('Start the camera to begin.')
  const [framePreviewUrl, setFramePreviewUrl] = useState('')
  const [latestResult, setLatestResult] = useState(null)
  const [savedResult, setSavedResult] = useState(null)
  const [selectedRoi, setSelectedRoi] = useState(null)
  const [roiSelectionMode, setRoiSelectionMode] = useState(false)
  const [autoDetect, setAutoDetect] = useState(true)

  async function enumerateCameras() {
    if (!navigator.mediaDevices?.enumerateDevices) return
    try {
      const devices = await navigator.mediaDevices.enumerateDevices()
      const inputs = devices.filter((d) => d.kind === 'videoinput')
      if (!mountedRef.current) return
      setCameraDevices(inputs)
      setSelectedDeviceId((prev) => prev || (inputs[0]?.deviceId ?? ''))
    } catch {}
  }

  useEffect(() => {
    mountedRef.current = true
    void enumerateCameras()
    const handleDeviceChange = () => { void enumerateCameras() }
    navigator.mediaDevices?.addEventListener('devicechange', handleDeviceChange)
    return () => {
      mountedRef.current = false
      inspectionActiveRef.current = false
      if (timerRef.current !== null) globalThis.clearInterval(timerRef.current)
      requestRef.current?.abort()
      streamRef.current?.getTracks().forEach((track) => track.stop())
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
      navigator.mediaDevices?.removeEventListener('devicechange', handleDeviceChange)
    }
  }, [])

  async function startCamera() {
    setCameraError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('This browser does not provide camera access. Open the dashboard on localhost or HTTPS.')
      return
    }
    setStartingCamera(true)
    await enumerateCameras()
    try {
      const videoConstraints = { width: { ideal: 640 }, height: { ideal: 480 } }
      if (selectedDeviceId) videoConstraints.deviceId = { exact: selectedDeviceId }
      const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false })
      if (!mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      streamRef.current = stream
      videoRef.current.srcObject = stream
      await videoRef.current.play()
      await enumerateCameras()
      setCameraActive(true)
      setStatus('Capture a reference frame and select the whole bottle before inspection.')
    } catch (cameraFailure) {
      if (!mountedRef.current) return
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
      if (videoRef.current) videoRef.current.srcObject = null
      const messages = {
        NotAllowedError: 'Camera permission was denied. Allow camera access in your browser and try again.',
        NotFoundError: 'No camera was found. Connect a camera and try again.',
        NotReadableError: 'The camera is busy in another application.',
        OverconstrainedError: 'The selected camera could not be opened. Choose a different camera.',
      }
      setCameraError(messages[cameraFailure.name] || 'The camera could not be started.')
      setCameraActive(false)
    } finally {
      if (mountedRef.current) setStartingCamera(false)
    }
  }

  function stopInspection(message = 'Live inspection stopped.') {
    inspectionActiveRef.current = false
    pausedRef.current = false
    if (timerRef.current !== null) {
      globalThis.clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (mountedRef.current) {
      setInspectionActive(false)
      setPaused(false)
      setStatus(message)
    }
  }

  function pauseInspection() {
    if (!inspectionActiveRef.current || pausedRef.current) return
    pausedRef.current = true
    if (mountedRef.current) {
      setPaused(true)
      setStatus('Inspection paused. Press Resume to continue.')
    }
  }

  function resumeInspection() {
    if (!inspectionActiveRef.current || !pausedRef.current) return
    pausedRef.current = false
    if (mountedRef.current) {
      setPaused(false)
      setStatus('Inspection resumed.')
    }
    void inspectFrame()
  }

  function stopCamera() {
    stopInspection('Camera stopped.')
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraActive(false)
    setSelectedRoi(null)
    setRoiSelectionMode(false)
  }

  async function captureFrame() {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      throw new Error('Wait for a camera frame before capturing.')
    }
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight))
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale))
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale))
    const context = canvas.getContext('2d')
    if (!context) throw new Error('The browser could not prepare a camera frame.')
    context.drawImage(video, 0, 0, canvas.width, canvas.height)
    const frame = await new Promise((resolve) => {
      canvas.toBlob(resolve, 'image/jpeg', 0.82)
    })
    if (!frame) throw new Error('The browser could not encode a camera frame.')
    latestFrameRef.current = frame
    const nextPreviewUrl = URL.createObjectURL(frame)
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = nextPreviewUrl
    if (mountedRef.current) setFramePreviewUrl(nextPreviewUrl)
    return frame
  }

  async function captureRoiFrame() {
    try {
      setLatestResult(null)
      setRoiSelectionMode(true)
      await captureFrame()
      setStatus('Drag around the complete bottle, including a small border.')
    } catch (captureFailure) {
      setRoiSelectionMode(false)
      setCameraError(captureFailure.message)
    }
  }

  async function inspectFrame() {
    if (!inspectionActiveRef.current || busyRef.current || pausedRef.current) return

    // Deduplication: suppress repeated defect submissions within cooldown window
    const now = Date.now()
    if (now < defectCooldownRef.current) {
      const remaining = Math.ceil((defectCooldownRef.current - now) / 1000)
      if (mountedRef.current) setStatus(`Defect already reported — resuming submissions in ${remaining}s.`)
      return
    }

    busyRef.current = true
    setFrameBusy(true)
    const controller = new AbortController()
    requestRef.current = controller
    try {
      const frame = await captureFrame()
      if (!inspectionActiveRef.current || controller.signal.aborted || pausedRef.current) return
      const detectorLabel = detector === 'roboflow' ? 'Roboflow DINOv2' : 'PatchCore'
      setStatus(autoDetect ? `Sending frame to ${detectorLabel}…` : `Sending captured frame to ${detectorLabel}…`)
      const roi = autoDetect ? null : selectedRoi
      const result = await inspectLiveFrame(frame, controller.signal, roi, detector)
      if (!mountedRef.current) return
      setLatestResult(result)
      setCameraError('')
      if (result.roi_status === 'no_bottle') {
        setStatus(
          autoDetect
            ? 'No bottle detected. Center a bottle in view or switch to Manual ROI.'
            : 'No bottle detected. Center one bottle in the camera view.',
        )
      } else if (result.roi_status === 'multiple_bottles') {
        setStatus('Multiple bottles detected. Show one bottle at a time.')
      } else {
        const decision = result.decision
        if (decision === 'defect') {
          defectCooldownRef.current = Date.now() + 8000
        }
        const decisionText = decision === 'defect' ? 'Defect detected' : decision === 'uncertain' ? 'Uncertain — sent for review' : 'Normal'
        setStatus(
          inspectionActiveRef.current
            ? `Latest frame: ${decisionText}.`
            : `Inspection stopped. Last frame: ${decision}.`,
        )
      }
    } catch (frameFailure) {
      if (frameFailure.name === 'AbortError') return
      if (!mountedRef.current) return
      inspectionActiveRef.current = false
      if (timerRef.current !== null) {
        globalThis.clearInterval(timerRef.current)
        timerRef.current = null
      }
      setInspectionActive(false)
      setStatus('Live inspection paused after an error.')
      setCameraError(frameFailure.message)
    } finally {
      busyRef.current = false
      requestRef.current = null
      if (mountedRef.current) setFrameBusy(false)
    }
  }

  function startInspection() {
    if (!streamRef.current || inspectionActiveRef.current || saving) return
    if (!autoDetect && !selectedRoi) {
      setStatus('Manual ROI mode: capture a frame and drag around the bottle first.')
      return
    }
    setCameraError('')
    setRoiSelectionMode(false)
    defectCooldownRef.current = 0
    pausedRef.current = false
    inspectionActiveRef.current = true
    setInspectionActive(true)
    setPaused(false)
    const detectorLabel = detector === 'roboflow' ? 'Roboflow DINOv2' : 'PatchCore'
    setStatus(
      autoDetect
        ? `Auto-detecting bottle every ${intervalMs / 1000}s via ${detectorLabel}. Busy frames are skipped.`
        : `Capturing frames every ${intervalMs / 1000}s with manual ROI. Busy frames are skipped.`,
    )
    void inspectFrame()
    timerRef.current = globalThis.setInterval(() => {
      if (!busyRef.current && !pausedRef.current) void inspectFrame()
    }, intervalMs)
  }

  async function saveInspection() {
    if (saving || busyRef.current) return
    if (!autoDetect && !selectedRoi) {
      setCameraError('Manual ROI mode: capture a frame and drag around the bottle before saving.')
      return
    }
    stopInspection('Preparing inspection to save.')
    setSaving(true)
    setCameraError('')
    try {
      const frame = streamRef.current ? await captureFrame() : latestFrameRef.current
      if (!frame) throw new Error('Start the camera or capture a frame before saving.')
      const image = new File([frame], 'live-frame.jpg', { type: 'image/jpeg' })
      const roi = autoDetect ? null : selectedRoi
      const result = await uploadInspection(image, roi, detector)
      if (!mountedRef.current) return
      setSavedResult(result)
      setLatestResult((current) => current || result)
      setStatus(`Inspection ${result.inspection_id} was saved.`)
      refresh()
    } catch (saveFailure) {
      if (mountedRef.current) setCameraError(saveFailure.message)
    } finally {
      if (mountedRef.current) setSaving(false)
    }
  }

  const hasPrediction = latestResult
    && (!latestResult.roi_status || latestResult.roi_status === 'detected')
  const frameSize = latestResult?.frame_size
  const roiBox = latestResult?.roi_bbox
  const displayRoi = hasPrediction && frameSize && roiBox
    ? {
      x1: roiBox.x1 / frameSize.width,
      y1: roiBox.y1 / frameSize.height,
      x2: roiBox.x2 / frameSize.width,
      y2: roiBox.y2 / frameSize.height,
    }
    : selectedRoi

  const detectionLabel = hasPrediction
    ? latestResult.roi_source === 'yolo'
      ? `YOLO auto-detect${latestResult.roi_confidence != null ? ` (${(latestResult.roi_confidence * 100).toFixed(0)}% conf)` : ''}`
      : latestResult.roi_source === 'manual'
        ? 'Manual ROI'
        : latestResult.roi_source === 'contour'
          ? 'Auto (contour)'
          : (latestResult.roi_source ?? 'Auto')
    : null

  const decisionDisplay = hasPrediction
    ? latestResult.decision === 'defect' ? 'Defect'
      : latestResult.decision === 'uncertain' ? 'Uncertain'
      : 'Normal'
    : null

  return (
    <section className="page-section live-inspection">
      <div className="section-heading">
        <div><p className="eyebrow">CAMERA-BASED QUALITY CHECK</p><h2>Live Inspection</h2></div>
      </div>
      <p className="muted">
        {autoDetect
          ? 'Auto mode: the detector localizes the bottle each frame. Switch to Manual ROI when auto-detection fails.'
          : 'Manual ROI mode: capture a reference frame and drag around the complete bottle before starting.'}
      </p>
      {cameraError && <div className="notice error" role="alert">{cameraError}</div>}
      <div className="live-controls panel">
        <div className="live-selectors">
          <label className="live-selector-label">
            Camera
            <select
              className="live-selector"
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
              disabled={cameraActive}
            >
              {cameraDevices.length === 0
                ? <option value="">Default camera</option>
                : cameraDevices.map((d) => (
                    <option key={d.deviceId} value={d.deviceId}>
                      {d.label || `Camera ${d.deviceId.slice(0, 8)}`}
                    </option>
                  ))}
            </select>
          </label>
          <label className="live-selector-label">
            Detector
            <select
              className="live-selector"
              value={detector}
              onChange={(e) => setDetector(e.target.value)}
              disabled={inspectionActive || saving}
            >
              <option value="roboflow">Roboflow DINOv2 (bottles)</option>
              <option value="patchcore">PatchCore (MVTec)</option>
            </select>
          </label>
          <label className="live-selector-label">
            Interval
            <select
              className="live-selector"
              value={intervalMs}
              onChange={(e) => setIntervalMs(Number(e.target.value))}
              disabled={inspectionActive || saving}
            >
              <option value={1000}>1 s</option>
              <option value={2000}>2 s</option>
              <option value={3000}>3 s</option>
              <option value={5000}>5 s</option>
            </select>
          </label>
        </div>
        <div className="button-row">
          <button className="button primary" onClick={startCamera} disabled={cameraActive || startingCamera || saving}>
            {startingCamera ? 'Starting camera…' : 'Start Camera'}
          </button>
          <button className="button secondary" onClick={stopCamera} disabled={!cameraActive || saving}>Stop Camera</button>
          <button
            className={`button ${autoDetect ? 'secondary' : 'primary'}`}
            onClick={() => { setAutoDetect((v) => !v); setStatus(autoDetect ? 'Manual ROI mode: capture a frame and drag the bottle region.' : 'Auto mode: the detector will localize the bottle each frame.') }}
            disabled={inspectionActive || saving}
            title={autoDetect ? 'Switch to manual ROI selection' : 'Switch to auto-detection'}
          >
            {autoDetect ? 'Switch to Manual ROI' : 'Switch to Auto Detect'}
          </button>
          {!autoDetect && <>
            <button className="button secondary" onClick={captureRoiFrame} disabled={!cameraActive || inspectionActive || frameBusy || saving}>Capture ROI frame</button>
            <button className="button secondary" onClick={() => { setSelectedRoi(null); setRoiSelectionMode(true); setStatus('Drag around the complete bottle in the captured frame.') }} disabled={!framePreviewUrl || inspectionActive || saving}>Reselect ROI</button>
            <button className="button secondary" onClick={() => { setSelectedRoi(null); setRoiSelectionMode(false) }} disabled={!selectedRoi || inspectionActive || saving}>Clear ROI</button>
          </>}
          <button className="button success" onClick={startInspection} disabled={!cameraActive || inspectionActive || saving || (!autoDetect && !selectedRoi)}>Start Inspection</button>
          {inspectionActive && !paused && (
            <button className="button secondary" onClick={pauseInspection}>Pause</button>
          )}
          {inspectionActive && paused && (
            <button className="button primary" onClick={resumeInspection}>Resume</button>
          )}
          <button className="button secondary" onClick={() => stopInspection()} disabled={!inspectionActive}>Stop Inspection</button>
          <button className="button primary" onClick={saveInspection} disabled={saving || frameBusy || (!autoDetect && !selectedRoi) || (!cameraActive && !latestFrameRef.current)}>
            {saving ? 'Saving inspection…' : 'Capture and Save Inspection'}
          </button>
        </div>
        <p className="live-status" role="status">{frameBusy ? 'Processing a camera frame…' : status}</p>
      </div>
      <div className="live-grid">
        <article className="panel">
          <div className="panel-heading"><div><p className="eyebrow">CAMERA FEED</p><h3>{cameraActive ? 'Camera connected' : 'Camera stopped'}</h3></div></div>
          <video ref={videoRef} className="live-video" autoPlay muted playsInline aria-label="Live camera preview" />
          <canvas ref={canvasRef} className="capture-canvas" aria-hidden="true" />
        </article>
        <article className="panel live-result">
          <div className="panel-heading"><div><p className="eyebrow">LATEST PREDICTION</p><h3>Frame result</h3></div></div>
          {hasPrediction ? (
            <div className="live-metrics">
              <p><span>Anomaly score</span><strong>{Number(latestResult.anomaly_score).toFixed(5)}</strong></p>
              <p><span>Prediction</span><strong className={`live-decision ${latestResult.decision}`}>{decisionDisplay}</strong></p>
              <p><span>Detection</span><strong>{detectionLabel}</strong></p>
              <p><span>Model</span><strong>{latestResult.model_name ?? latestResult.detector ?? detector}</strong></p>
              <p><span>Processing time</span><strong>{Number(latestResult.processing_time_seconds ?? latestResult._processing_time_seconds ?? 0).toFixed(2)} s</strong></p>
            </div>
          ) : latestResult?.roi_status === 'no_bottle' ? (
            <Empty>No bottle detected. {autoDetect ? 'Center a bottle in view or switch to Manual ROI.' : 'Center one bottle in the camera view.'}</Empty>
          ) : latestResult?.roi_status === 'multiple_bottles' ? (
            <Empty>Multiple bottles detected. Inspect one bottle at a time.</Empty>
          ) : <Empty>No frame has been analyzed yet.</Empty>}
        </article>
      </div>
      <div className="live-grid live-visuals">
        {framePreviewUrl && (
          <figure className="panel">
            <figcaption>{roiSelectionMode ? 'Drag to select the full bottle ROI' : 'Latest captured frame and ROI'}</figcaption>
            <RoiSelector
              src={framePreviewUrl}
              alt="Latest captured camera frame"
              box={displayRoi}
              interactive={roiSelectionMode}
              onChange={(box) => {
                setSelectedRoi(box)
                setRoiSelectionMode(false)
                setStatus('Bottle ROI selected. Start inspection when ready.')
              }}
            />
          </figure>
        )}
        {hasPrediction && latestResult.roi_data_url && (
          <figure className="panel"><figcaption>Detected bottle ROI</figcaption><img src={latestResult.roi_data_url} alt="Cropped bottle region" /></figure>
        )}
        {hasPrediction && <figure className="panel"><figcaption>ROI anomaly heatmap</figcaption><img src={latestResult.heatmap_data_url} alt="Anomaly heatmap mapped to the camera frame" /></figure>}
        {hasPrediction && <figure className="panel"><figcaption>Full-frame heatmap overlay</figcaption><img src={latestResult.overlay_data_url} alt="ROI heatmap overlaid on the original frame" /></figure>}
      </div>
      {savedResult && (
        <div className="notice upload-result" role="status">
          Saved inspection {savedResult.inspection_id}: {savedResult.decision}, score {Number(savedResult.anomaly_score).toFixed(5)}.
        </div>
      )}
    </section>
  )
}

function OverviewPage({ overview, loading }) {
  const cards = overview ? [
    ['Total inspections', overview.total_inspections, 'total'],
    ['Normal', overview.normal, 'normal'],
    ['Uncertain', overview.uncertain, 'uncertain'],
    ['Defect', overview.defect, 'defect'],
    ['Open tickets', overview.open_tickets, 'open'],
    ['Pending reviews', overview.pending_reviews, 'pending'],
    ['Sent to review', `${(overview.share_sent_to_review * 100).toFixed(1)}%`, 'review-share'],
  ] : []
  const maxDecisionCount = overview ? Math.max(overview.normal, overview.uncertain, overview.defect, 1) : 1

  if (loading) return <Loading />
  if (!overview) return <Empty>Overview information is not available.</Empty>

  return (
    <section className="page-section">
      <div className="section-heading">
        <div><p className="eyebrow">LIVE INSPECTION SUMMARY</p><h2>Production at a glance</h2></div>
      </div>
      <div className="metric-grid">
        {cards.map(([label, value, tone]) => (
          <article className={`metric-card tone-${tone}`} key={label}>
            <span>{label}</span><strong>{value}</strong>
          </article>
        ))}
      </div>
      <div className="overview-grid">
        <article className="panel">
          <div className="panel-heading"><div><p className="eyebrow">CLASSIFICATION</p><h3>Decision split</h3></div></div>
          <div className="bar-list">
            {decisions.map((decision) => {
              const count = overview[decision]
              return (
                <div className="bar-row" key={decision}>
                  <span>{decision}</span>
                  <div className="bar-track" aria-label={`${decision}: ${count}`}>
                    <div className={`bar-fill ${decision}`} style={{ width: `${(count / maxDecisionCount) * 100}%` }} />
                  </div>
                  <strong>{count}</strong>
                </div>
              )
            })}
          </div>
        </article>
        <article className="panel threshold-panel">
          <div className="panel-heading"><div><p className="eyebrow">MODEL SETTINGS</p><h3>Detector thresholds</h3></div></div>
          <div className="threshold-row"><span>Low threshold</span><strong>{Number(overview.thresholds.low_threshold).toFixed(6)}</strong></div>
          <div className="threshold-row"><span>High threshold</span><strong>{Number(overview.thresholds.high_threshold).toFixed(6)}</strong></div>
          <p className="muted small">Scores are compared with these values to support review decisions.</p>
        </article>
      </div>
    </section>
  )
}

function InspectionsPage({ filter, setFilter, selectedId, setSelectedId, setError }) {
  const [inspections, setInspections] = useState([])
  const [ticketsByInspection, setTicketsByInspection] = useState({})
  const [detail, setDetail] = useState(null)
  const [loadingList, setLoadingList] = useState(true)
  const [loadingDetail, setLoadingDetail] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadResult, setUploadResult] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [selectedUploadRoi, setSelectedUploadRoi] = useState(null)
  const [selectedDetector, setSelectedDetector] = useState('dinov2')
  const fileInputRef = useRef(null)

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  useEffect(() => {
    let active = true
    setLoadingList(true)
    Promise.all([
      getInspections(filter === 'all' ? {} : { decision: filter }),
      getTickets({}),
    ])
      .then(([result, tickets]) => {
        if (active) {
          setInspections(result.items)
          setTicketsByInspection(
            Object.fromEntries(tickets.map((ticket) => [String(ticket.inspection_id), ticket])),
          )
        }
      })
      .catch((requestError) => { if (active) setError(requestError.message) })
      .finally(() => { if (active) setLoadingList(false) })
    return () => { active = false }
  }, [filter, setError])

  useEffect(() => {
    if (!selectedId) { setDetail(null); return undefined }
    let active = true
    setLoadingDetail(true)
    getInspection(selectedId)
      .then((result) => { if (active) setDetail(result) })
      .catch((requestError) => { if (active) setError(requestError.message) })
      .finally(() => { if (active) setLoadingDetail(false) })
    return () => { active = false }
  }, [selectedId, setError])

  async function handleUpload(event) {
    event.preventDefault()
    const file = event.currentTarget.elements.uploadFile?.files?.[0]
    if (!file) {
      setError('Choose a bottle image before uploading.')
      return
    }
    setUploading(true)
    setUploadResult(null)
    try {
      const result = await uploadInspection(file, selectedUploadRoi, selectedDetector)
      setUploadResult(result)
      setFilter('all')
      setSelectedId(result.inspection_id)
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setUploading(false)
    }
  }

  function handleFileSelection(event) {
    const file = event.currentTarget.files?.[0]
    if (!file) return
    const allowedExtensions = /\.(jpg|jpeg|png|bmp|tif|tiff)$/i
    if (!allowedExtensions.test(file.name)) {
      setError('Choose a JPG, PNG, BMP, TIFF or TIF bottle image.')
      event.currentTarget.value = ''
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl)
        setPreviewUrl('')
      }
      setSelectedUploadRoi(null)
      return
    }
    if (file.size > 10 * 1024 * 1024) {
      setError('Choose an image smaller than 10 MB.')
      event.currentTarget.value = ''
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl)
        setPreviewUrl('')
      }
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl(URL.createObjectURL(file))
    setSelectedUploadRoi(null)
  }

  function removePreview(event) {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl('')
    setSelectedUploadRoi(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  return (
    <section className="page-section">
      <div className="section-heading">
        <div><p className="eyebrow">IMAGE REVIEW</p><h2>Inspection records</h2></div>
        <div className="upload-controls">
          <form className="upload-form" onSubmit={handleUpload}>
            <input ref={fileInputRef} name="uploadFile" type="file" accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff,image/jpeg,image/png,image/bmp,image/tiff" onChange={handleFileSelection} />
            <label className="filter-control">Detector
              <select value={selectedDetector} onChange={(e) => setSelectedDetector(e.target.value)}>
                <option value="dinov2">DINOv2 + FAISS</option>
                <option value="patchcore">PatchCore (baseline)</option>
              </select>
            </label>
            <button className="button primary" type="submit" disabled={uploading}>
              {uploading ? 'Inspecting…' : 'Upload inspection'}
            </button>
          </form>
          <label className="filter-control">Decision
            <select value={filter} onChange={(event) => { setSelectedId(null); setFilter(event.target.value) }}>
              <option value="all">All decisions</option>
              {decisions.map((item) => <option key={item} value={item}>{item}</option>)}
            </select>
          </label>
        </div>
      </div>
      {uploadResult && (
        <div className="notice upload-result" role="status">
          Uploaded {uploadResult.filename}: score {Number(uploadResult.anomaly_score).toFixed(5)}, decision {uploadResult.decision}.
        </div>
      )}
      {previewUrl && (
        <div className="preview-card" role="group" aria-label="Selected image preview">
          <div className="preview-heading">
            <strong>{selectedUploadRoi ? 'Manual bottle ROI selected' : 'Image preview (drag to select ROI)'}</strong>
            <button type="button" className="button secondary compact" onClick={removePreview}>Remove preview</button>
          </div>
          <RoiSelector
            src={previewUrl}
            alt="Preview of the selected bottle image"
            box={selectedUploadRoi}
            interactive
            onChange={setSelectedUploadRoi}
          />
          <p className="muted small">A bright-background image can be segmented automatically; for other backgrounds, drag around the complete bottle before uploading.</p>
        </div>
      )}
      {loadingList ? <Loading /> : inspections.length === 0 ? <Empty>No inspections match this filter.</Empty> : (
        <DataTable headers={['ID', 'Image', 'Score', 'Decision', 'Ticket status']}>
          {inspections.map((inspection) => {
            const ticket = ticketsByInspection[String(inspection.id)]
            return (
              <tr
                key={inspection.id}
                className={`clickable-row ${String(selectedId) === String(inspection.id) ? 'selected-row' : ''}`}
                tabIndex="0"
                onClick={() => setSelectedId(inspection.id)}
                onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') setSelectedId(inspection.id) }}
              >
                <td>{inspection.id}</td>
                <td className="file-name">{inspection.image_path.split('/').pop()}</td>
                <td>{Number(inspection.score).toFixed(4)}</td>
                <td><StatusBadge value={inspection.decision} /></td>
                <td>{ticket ? <StatusBadge value={ticket.status} /> : <span className="muted">—</span>}</td>
              </tr>
            )
          })}
        </DataTable>
      )}
      {selectedId && (
        <div className="detail-panel panel">
          {loadingDetail ? <Loading /> : detail ? (
            <InspectionDetail detail={detail} />
          ) : <Empty>Inspection detail is not available.</Empty>}
        </div>
      )}
    </section>
  )
}

function InspectionDetail({ detail }) {
  const inspection = detail.inspection
  const ticket = detail.ticket || detail.tickets?.[0]
  const review = detail.review || detail.reviews?.[0]
  const score = Number(inspection.score)
  const [thresholdData, setThresholdData] = useState(null)
  useEffect(() => {
    getOverview().then((data) => setThresholdData(data.thresholds)).catch(() => setThresholdData(null))
  }, [])
  const low = thresholdData?.low_threshold ?? 0
  const high = thresholdData?.high_threshold ?? 1
  const max = Math.max(high * 1.25, score, 0.01)

  return (
    <div>
      <div className="section-heading detail-title"><div><p className="eyebrow">INSPECTION #{inspection.id}</p><h2>{inspection.image_path}</h2></div></div>
      <div className="image-pair">
        <figure><figcaption>Original image</figcaption><img src={`/api/images/original/${inspection.id}`} alt="Original inspected product" /></figure>
        <figure><figcaption>Anomaly heatmap</figcaption><img src={`/api/images/heatmap/${inspection.id}`} alt="Heatmap highlighting possible defects" /></figure>
        {String(inspection.image_path || '').includes('/inspections/') && (
          <>
            {detail.roi_available && (
              <figure><figcaption>Detected bottle ROI</figcaption><img src={`/api/images/roi/${inspection.id}`} alt="Cropped bottle region used for inspection" /></figure>
            )}
            <figure><figcaption>Heatmap overlay</figcaption><img src={`/api/images/overlay/${inspection.id}`} alt="Anomaly heatmap overlay" /></figure>
          </>
        )}
      </div>
      <div className="panel score-panel">
        <div className="panel-heading"><div><p className="eyebrow">MODEL SCORE</p><h3>{score.toFixed(5)}</h3></div><StatusBadge value={inspection.decision} /></div>
        {thresholdData ? (
          <>
            <div className="score-track">
              <span className="score-range" style={{ left: `${(low / max) * 100}%`, width: `${Math.max(0, ((high - low) / max) * 100)}%` }} />
              <span className="score-marker" style={{ left: `${Math.min(100, (score / max) * 100)}%` }} />
            </div>
            <div className="score-legend"><span>0</span><span>Low {low.toFixed(3)}</span><span>High {high.toFixed(3)}</span><span>{max.toFixed(3)}</span></div>
          </>
        ) : <p className="muted">Thresholds could not be loaded.</p>}
      </div>
      <div className="detail-grid">
        <article className="panel"><h3>Ticket</h3>{ticket ? <><p>{ticket.defect_type} · {ticket.severity}</p><StatusBadge value={ticket.status} /><pre>{ticket.procedure_text}</pre></> : <Empty>No ticket linked to this inspection.</Empty>}</article>
        <article className="panel"><h3>Review</h3>{review ? <><p>{review.reason}</p><StatusBadge value={review.reviewer_label || 'pending'} />{review.notes && <p>{review.notes}</p>}</> : <Empty>No review linked to this inspection.</Empty>}</article>
      </div>
      <h3 className="subheading">Agent decision log</h3>
      {(detail.decision_log || []).length === 0 ? <Empty>No log entries are available.</Empty> : (
        <ol className="timeline">
          {detail.decision_log.map((entry) => <li key={entry.id}><time>{entry.created_at}</time><strong>{entry.step} · {entry.tool_name}</strong><p>{entry.input_summary}</p><p>{entry.output_summary}</p></li>)}
        </ol>
      )}
    </div>
  )
}

function TicketsPage({ filters, setFilters, setError, onReport, refresh }) {
  const [tickets, setTickets] = useState([])
  const [loading, setLoading] = useState(true)
  const [draftStatuses, setDraftStatuses] = useState({})
  const [savingId, setSavingId] = useState(null)

  const query = useMemo(() => Object.fromEntries(
    Object.entries(filters).filter(([, value]) => value !== 'all'),
  ), [filters])

  useEffect(() => {
    let active = true
    setLoading(true)
    getTickets(query)
      .then((result) => { if (active) setTickets(result) })
      .catch((requestError) => { if (active) setError(requestError.message) })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [query, setError])

  const options = useMemo(() => ({
    severity: [...new Set(tickets.map((ticket) => ticket.severity).filter(Boolean))].sort(),
    defect_type: [...new Set(tickets.map((ticket) => ticket.defect_type).filter(Boolean))].sort(),
  }), [tickets])

  async function saveStatus(ticket) {
    setSavingId(ticket.id)
    try {
      await updateTicket(ticket.id, draftStatuses[ticket.id] || ticket.status)
      setTickets((current) => current.map((row) => row.id === ticket.id ? { ...row, status: draftStatuses[ticket.id] || row.status } : row))
      refresh()
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setSavingId(null)
    }
  }

  return (
    <section className="page-section">
      <div className="section-heading"><div><p className="eyebrow">CORRECTIVE ACTIONS</p><h2>Ticket management</h2></div></div>
      <div className="filter-row">
        <Filter label="Status" value={filters.status} onChange={(value) => setFilters({ ...filters, status: value })} options={statuses} />
        <Filter label="Severity" value={filters.severity} onChange={(value) => setFilters({ ...filters, severity: value })} options={options.severity} />
        <Filter label="Defect type" value={filters.defect_type} onChange={(value) => setFilters({ ...filters, defect_type: value })} options={options.defect_type} />
      </div>
      {loading ? <Loading /> : tickets.length === 0 ? <Empty>No tickets match these filters.</Empty> : (
        <DataTable headers={['ID', 'Inspection', 'Defect type', 'Severity', 'Status', 'Update status', 'Report']}>
          {tickets.map((ticket) => (
            <tr key={ticket.id}>
              <td>{ticket.id}</td><td>#{ticket.inspection_id}</td><td>{ticket.defect_type}</td><td><StatusBadge value={ticket.severity} /></td><td><StatusBadge value={ticket.status} /></td>
              <td><div className="inline-control">
                <select aria-label={`New status for ticket ${ticket.id}`} value={draftStatuses[ticket.id] || ticket.status} onChange={(event) => setDraftStatuses({ ...draftStatuses, [ticket.id]: event.target.value })}>
                  {statuses.map((status) => <option key={status} value={status}>{status.replace('_', ' ')}</option>)}
                </select>
                <button className="button secondary compact" disabled={savingId === ticket.id} onClick={() => saveStatus(ticket)}>{savingId === ticket.id ? 'Saving…' : 'Save'}</button>
              </div></td>
              <td><button className="button link-button" onClick={() => onReport(ticket.id)}>Open report</button></td>
            </tr>
          ))}
        </DataTable>
      )}
    </section>
  )
}

function Filter({ label, value, onChange, options }) {
  return (
    <label className="filter-control">{label}
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="all">All</option>
        {options.map((option) => <option key={option} value={option}>{String(option).replace('_', ' ')}</option>)}
      </select>
    </label>
  )
}

function ReviewPage({ setError, refresh }) {
  const [reviews, setReviews] = useState([])
  const [details, setDetails] = useState({})
  const [notes, setNotes] = useState({})
  const [loading, setLoading] = useState(true)
  const [savingId, setSavingId] = useState(null)

  const loadReviews = async () => {
    setLoading(true)
    try {
      const rows = await getReviews(true)
      setReviews(rows)
      const pairs = await Promise.all(rows.map(async (review) => [review.id, await getInspection(review.inspection_id)]))
      setDetails(Object.fromEntries(pairs))
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadReviews() }, [])

  async function resolve(review, label) {
    setSavingId(review.id)
    try {
      await resolveReview(review.id, label, notes[review.id] || '')
      await loadReviews()
      refresh()
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setSavingId(null)
    }
  }

  return (
    <section className="page-section">
      <div className="section-heading"><div><p className="eyebrow">HUMAN-IN-THE-LOOP</p><h2>Review queue</h2></div><span className="count-pill">{reviews.length} pending</span></div>
      {loading ? <Loading /> : reviews.length === 0 ? <Empty>There are no pending reviews.</Empty> : (
        <div className="review-list">
          {reviews.map((review) => {
            const inspection = details[review.id]?.inspection
            return (
              <article className="panel review-card" key={review.id}>
                <div className="panel-heading"><div><p className="eyebrow">INSPECTION #{review.inspection_id}</p><h3>{review.reason || 'Manual review requested'}</h3></div><strong>{inspection ? Number(inspection.score).toFixed(5) : '—'}</strong></div>
                {inspection && <div className="image-pair compact-images">
                  <figure><figcaption>Original</figcaption><img src={`/api/images/original/${inspection.id}`} alt="Original image pending review" /></figure>
                  <figure><figcaption>Heatmap</figcaption><img src={`/api/images/heatmap/${inspection.id}`} alt="Heatmap pending review" /></figure>
                </div>}
                <label className="notes-label">Reviewer notes
                  <textarea rows="3" value={notes[review.id] || ''} onChange={(event) => setNotes({ ...notes, [review.id]: event.target.value })} />
                </label>
                <div className="button-row">
                  <button className="button danger" disabled={savingId === review.id} onClick={() => resolve(review, 'defect')}>Confirm defect</button>
                  <button className="button success" disabled={savingId === review.id} onClick={() => resolve(review, 'normal')}>Confirm normal</button>
                </div>
              </article>
            )
          })}
        </div>
      )}
    </section>
  )
}

function ReportsPage({ selectedId, setSelectedId, setError }) {
  const [tickets, setTickets] = useState([])
  const [loading, setLoading] = useState(true)
  const [reportLoading, setReportLoading] = useState(false)
  const [reportReady, setReportReady] = useState(false)
  const [downloading, setDownloading] = useState(false)
  useEffect(() => {
    let active = true
    getTickets({})
      .then((rows) => { if (active) { setTickets(rows); if (!selectedId && rows.length) setSelectedId(String(rows[0].id)) } })
      .catch((requestError) => { if (active) setError(requestError.message) })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [setError, selectedId, setSelectedId])

  const selectedTicket = tickets.find((ticket) => String(ticket.id) === String(selectedId))

  useEffect(() => {
    if (!selectedId) {
      setReportReady(false)
      return undefined
    }
    let active = true
    setReportLoading(true)
    setReportReady(false)
    getReportInfo(selectedId)
      .then(() => { if (active) setReportReady(true) })
      .catch((requestError) => { if (active) setError(requestError.message) })
      .finally(() => { if (active) setReportLoading(false) })
    return () => { active = false }
  }, [selectedId, setError])

  async function download() {
    if (!selectedId) return
    setDownloading(true)
    try {
      const blob = await getReport(selectedId)
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `inspection-${selectedTicket?.inspection_id || selectedId}-report.html`
      link.click()
      URL.revokeObjectURL(url)
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setDownloading(false)
    }
  }

  return (
    <section className="page-section">
      <div className="section-heading"><div><p className="eyebrow">AUDIT-READY DOCUMENTS</p><h2>Inspection reports</h2></div></div>
      {loading ? <Loading /> : tickets.length === 0 ? <Empty>No tickets are available for reporting.</Empty> : (
        <>
          <div className="report-toolbar">
            <label className="filter-control">Choose a ticket
              <select value={selectedId} onChange={(event) => setSelectedId(event.target.value)}>
                {tickets.map((ticket) => <option key={ticket.id} value={ticket.id}>Ticket #{ticket.id} · inspection #{ticket.inspection_id} · {ticket.defect_type}</option>)}
              </select>
            </label>
            <button className="button primary" disabled={downloading} onClick={download}>{downloading ? 'Preparing…' : 'Download report'}</button>
          </div>
          {reportLoading && <Loading />}
          {reportReady && <iframe className="report-frame" title="Printable inspection report" src={`/api/reports/${selectedId}/html`} />}
        </>
      )}
    </section>
  )
}

export default Dashboard
