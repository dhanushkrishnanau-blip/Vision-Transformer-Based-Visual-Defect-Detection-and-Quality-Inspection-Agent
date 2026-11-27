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
  runAudit,
  chatWithAssistant,
} from './api.js'
import './styles.css'

const pages = ['Overview', 'Inspections', 'Live Inspection', 'Tickets', 'Review queue', 'Reports', 'AI Auditor']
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
        {page === 'AI Auditor' && (
          <AuditPage setError={setError} />
        )}
      </main>
    </div>
  )
}

const DETECTOR_LABELS = {
  hybrid:   'Hybrid YOLOv8n + DINOv2',
  yolo:     'YOLOv8n Fast',
  roboflow: 'Roboflow DINOv2',
  patchcore:'PatchCore',
}

const YOLO_STATE_LABELS = {
  'NO BOTTLE': 'No Bottle',
  PASS:        'Pass',
  REVIEW:      'Review',
  DEFECT:      'Defect Detected',
}

async function drawAnnotatedFrame(blob, detections, frameSize) {
  if (!blob || !detections?.length || !frameSize?.width) return null
  const canvas = document.createElement('canvas')
  canvas.width  = frameSize.width
  canvas.height = frameSize.height
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  const img = new Image()
  const imgUrl = URL.createObjectURL(blob)
  await new Promise(resolve => { img.onload = resolve; img.onerror = resolve; img.src = imgUrl })
  URL.revokeObjectURL(imgUrl)
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height)

  for (const det of detections) {
    const [x1, y1, x2, y2] = det.box
    const color = det.is_defect ? '#d41e22' : '#1a7ec8'
    ctx.lineWidth   = det.is_defect ? 3 : 2
    ctx.strokeStyle = color
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)

    const label = `${det.class_name}  ${(det.conf * 100).toFixed(0)}%`
    ctx.font = 'bold 12px Segoe UI,Arial,sans-serif'
    const tw  = ctx.measureText(label).width
    const ly  = Math.max(y1, 20)
    ctx.fillStyle = det.is_defect ? 'rgba(212,30,34,0.85)' : 'rgba(26,126,200,0.85)'
    ctx.fillRect(x1, ly - 19, tw + 8, 21)
    ctx.fillStyle = '#fff'
    ctx.fillText(label, x1 + 4, ly - 4)
  }

  return new Promise(resolve => canvas.toBlob(b => resolve(b ? URL.createObjectURL(b) : null), 'image/jpeg', 0.9))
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
  const annotatedUrlRef = useRef('')
  const defectCooldownRef = useRef(0)
  const heatmapCounterRef = useRef(0)
  const fpsTimesRef = useRef([])
  const [cameraDevices, setCameraDevices] = useState([])
  const [selectedDeviceId, setSelectedDeviceId] = useState('')
  const [detector, setDetector] = useState('hybrid')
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
  const [annotatedFrameUrl, setAnnotatedFrameUrl] = useState('')
  const [latestResult, setLatestResult] = useState(null)
  const [savedResult, setSavedResult] = useState(null)
  const [selectedRoi, setSelectedRoi] = useState(null)
  const [roiSelectionMode, setRoiSelectionMode] = useState(false)
  const [autoDetect, setAutoDetect] = useState(true)
  const [fps, setFps] = useState(0)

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
      if (annotatedUrlRef.current) URL.revokeObjectURL(annotatedUrlRef.current)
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

    const now = Date.now()
    if (now < defectCooldownRef.current) {
      const remaining = Math.ceil((defectCooldownRef.current - now) / 1000)
      if (mountedRef.current) setStatus(`Defect already reported — resuming in ${remaining}s.`)
      return
    }

    busyRef.current = true
    setFrameBusy(true)
    const controller = new AbortController()
    requestRef.current = controller
    try {
      const frame = await captureFrame()
      if (!inspectionActiveRef.current || controller.signal.aborted || pausedRef.current) return

      // Dual-interval for hybrid: fast YOLO every frame, full hybrid every 3rd
      let effectiveDetector = detector
      if (detector === 'hybrid') {
        heatmapCounterRef.current++
        effectiveDetector = heatmapCounterRef.current % 3 === 0 ? 'hybrid' : 'yolo'
      }

      const detLabel = DETECTOR_LABELS[detector] || detector
      setStatus(`Sending frame to ${detLabel}…`)
      const roi = autoDetect ? null : selectedRoi
      const result = await inspectLiveFrame(frame, controller.signal, roi, effectiveDetector)
      if (!mountedRef.current) return

      setCameraError('')

      // Merge: when running fast YOLO sub-call, preserve existing heatmap from last hybrid call
      if (effectiveDetector === 'yolo' && detector === 'hybrid') {
        setLatestResult(prev => {
          if (!result || result.roi_status === 'no_bottle' || result.roi_status === 'multiple_bottles') {
            return { ...(prev || {}), ...result }
          }
          return {
            ...(prev || {}),
            ...result,
            heatmap_data_url: prev?.heatmap_data_url,
            overlay_data_url: prev?.overlay_data_url,
            roi_data_url:     prev?.roi_data_url,
          }
        })
      } else {
        setLatestResult(result)
      }

      // FPS tracking
      fpsTimesRef.current.push(Date.now())
      if (fpsTimesRef.current.length > 10) fpsTimesRef.current.shift()
      if (fpsTimesRef.current.length >= 2) {
        const elapsed = (fpsTimesRef.current[fpsTimesRef.current.length - 1] - fpsTimesRef.current[0]) / 1000
        setFps((fpsTimesRef.current.length - 1) / Math.max(elapsed, 0.001))
      }

      // Annotated frame with YOLO boxes
      const dets = result?.detections
      if (dets?.length > 0 && result?.frame_size && latestFrameRef.current) {
        drawAnnotatedFrame(latestFrameRef.current, dets, result.frame_size).then(url => {
          if (!mountedRef.current || !url) return
          if (annotatedUrlRef.current) URL.revokeObjectURL(annotatedUrlRef.current)
          annotatedUrlRef.current = url
          setAnnotatedFrameUrl(url)
        })
      }

      if (result.roi_status === 'no_bottle') {
        setStatus(autoDetect
          ? 'No bottle detected. Center a bottle in view or switch to Manual ROI.'
          : 'No bottle detected. Center one bottle in the camera view.')
      } else if (result.roi_status === 'multiple_bottles') {
        setStatus('Multiple bottles detected. Show one bottle at a time.')
      } else if (result.roi_status === 'error') {
        setCameraError(result.error || 'Inference service unavailable.')
      } else {
        const decision = result.decision
        if (decision === 'defect') defectCooldownRef.current = Date.now() + 8000
        const yoloState = result.yolo_state
        const stateText = yoloState
          ? (YOLO_STATE_LABELS[yoloState] || yoloState)
          : (decision === 'defect' ? 'Defect detected' : decision === 'uncertain' ? 'Uncertain — sent for review' : 'Normal')
        setStatus(inspectionActiveRef.current
          ? `Latest: ${stateText}.`
          : `Stopped. Last frame: ${stateText}.`)
      }
    } catch (frameFailure) {
      if (frameFailure.name === 'AbortError') return
      if (!mountedRef.current) return
      inspectionActiveRef.current = false
      if (timerRef.current !== null) { globalThis.clearInterval(timerRef.current); timerRef.current = null }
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
    heatmapCounterRef.current = 0
    fpsTimesRef.current = []
    setFps(0)
    pausedRef.current = false
    inspectionActiveRef.current = true
    setInspectionActive(true)
    setPaused(false)
    const detLabel = DETECTOR_LABELS[detector] || detector
    setStatus(autoDetect
      ? `Auto-detecting every ${intervalMs / 1000}s via ${detLabel}. Busy frames are skipped.`
      : `Capturing every ${intervalMs / 1000}s with manual ROI. Busy frames skipped.`)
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
      // hybrid/yolo use dinov2 for the permanent record (avoids auto-ticket on 21.7% FP rate)
      const saveDetector = (detector === 'hybrid' || detector === 'yolo') ? 'dinov2' : detector
      const result = await uploadInspection(image, roi, saveDetector)
      if (!mountedRef.current) return
      setSavedResult(result)
      setLatestResult((current) => current || result)
      setStatus(`Inspection ${result.inspection_id} saved (${saveDetector}).`)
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
  const roiBox    = latestResult?.roi_bbox
  const displayRoi = hasPrediction && frameSize && roiBox
    ? { x1: roiBox.x1 / frameSize.width, y1: roiBox.y1 / frameSize.height,
        x2: roiBox.x2 / frameSize.width, y2: roiBox.y2 / frameSize.height }
    : selectedRoi

  const detectionLabel = hasPrediction
    ? latestResult.yolo_state
      ? `YOLOv8n (${latestResult.yolo_state})`
      : latestResult.roi_source === 'yolo'
        ? `YOLO auto-detect${latestResult.roi_confidence != null ? ` (${(latestResult.roi_confidence * 100).toFixed(0)}% conf)` : ''}`
        : latestResult.roi_source === 'manual' ? 'Manual ROI'
        : latestResult.roi_source === 'contour' ? 'Auto (contour)'
        : (latestResult.roi_source ?? 'Auto')
    : null

  const decisionDisplay = hasPrediction
    ? latestResult.decision === 'defect' ? 'Defect'
      : latestResult.decision === 'uncertain' ? 'Uncertain'
      : 'Normal'
    : null

  const yoloDefects = hasPrediction && latestResult.detections
    ? latestResult.detections.filter(d => d.is_defect && d.conf >= 0.25)
    : []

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
              onChange={(e) => { setDetector(e.target.value); heatmapCounterRef.current = 0 }}
              disabled={inspectionActive || saving}
            >
              <option value="hybrid">Hybrid YOLOv8n + DINOv2 (recommended)</option>
              <option value="yolo">YOLOv8n Fast (YOLO only)</option>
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
            {saving ? 'Saving inspection…' : 'Confirm and Save Inspection'}
          </button>
        </div>
        <p className="live-status" role="status">{frameBusy ? 'Processing camera frame…' : status}</p>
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
              {latestResult.yolo_state && (
                <p><span>YOLO state</span>
                  <strong className={`yolo-state-badge yolo-state-${latestResult.yolo_state.toLowerCase().replace(' ', '-')}`}>
                    {YOLO_STATE_LABELS[latestResult.yolo_state] || latestResult.yolo_state}
                  </strong>
                </p>
              )}
              <p><span>Decision</span><strong className={`live-decision ${latestResult.decision}`}>{decisionDisplay}</strong></p>
              {latestResult.anomaly_score > 0 && (
                <p><span>DINOv2 score {detector === 'hybrid' ? '(advisory)' : ''}</span><strong>{Number(latestResult.anomaly_score).toFixed(5)}</strong></p>
              )}
              <p><span>Detection</span><strong>{detectionLabel}</strong></p>
              <p><span>Model</span><strong>{latestResult.model_name ?? latestResult.detector ?? detector}</strong></p>
              {latestResult.inference_ms != null && (
                <p><span>YOLO latency</span><strong>{Number(latestResult.inference_ms).toFixed(0)} ms</strong></p>
              )}
              {fps > 0 && <p><span>FPS</span><strong>{fps.toFixed(1)}</strong></p>}
              <p><span>Processing time</span><strong>{Number(latestResult.processing_time_seconds ?? latestResult._processing_time_seconds ?? 0).toFixed(2)} s</strong></p>
              {yoloDefects.length > 0 && (
                <div className="yolo-defect-list">
                  <p className="eyebrow" style={{margin:'10px 0 6px'}}>DETECTED DEFECTS</p>
                  {yoloDefects.map((d, i) => (
                    <div key={i} className="yolo-defect-item">
                      <span>{d.class_name}</span>
                      <strong>{(d.conf * 100).toFixed(0)}%</strong>
                    </div>
                  ))}
                </div>
              )}
              {hasPrediction && latestResult.detections?.length > 0 && yoloDefects.length === 0 && (
                <div className="yolo-defect-list">
                  <div className="yolo-defect-item yolo-normal-item"><span>No defects detected</span><strong>PASS</strong></div>
                </div>
              )}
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
            <figcaption>{roiSelectionMode ? 'Drag to select the full bottle ROI' : 'Latest captured frame'}</figcaption>
            <RoiSelector
              src={framePreviewUrl}
              alt="Latest captured camera frame"
              box={!annotatedFrameUrl ? displayRoi : null}
              interactive={roiSelectionMode}
              onChange={(box) => {
                setSelectedRoi(box)
                setRoiSelectionMode(false)
                setStatus('Bottle ROI selected. Start inspection when ready.')
              }}
            />
          </figure>
        )}
        {annotatedFrameUrl && (
          <figure className="panel">
            <figcaption>YOLO detections</figcaption>
            <img src={annotatedFrameUrl} alt="Camera frame with YOLO bounding boxes" />
          </figure>
        )}
        {hasPrediction && latestResult.heatmap_data_url && (
          <figure className="panel"><figcaption>DINOv2 anomaly heatmap {detector === 'hybrid' ? '(advisory)' : ''}</figcaption><img src={latestResult.heatmap_data_url} alt="Anomaly heatmap" /></figure>
        )}
        {hasPrediction && latestResult.overlay_data_url && (
          <figure className="panel"><figcaption>Heatmap overlay</figcaption><img src={latestResult.overlay_data_url} alt="ROI heatmap overlaid on the original frame" /></figure>
        )}
        {hasPrediction && latestResult.roi_data_url && (
          <figure className="panel"><figcaption>Detected bottle ROI</figcaption><img src={latestResult.roi_data_url} alt="Cropped bottle region" /></figure>
        )}
      </div>
      {savedResult && (
        <div className="notice upload-result" role="status">
          Saved inspection {savedResult.inspection_id}: {savedResult.decision}, score {Number(savedResult.anomaly_score).toFixed(5)}.
          {(detector === 'hybrid' || detector === 'yolo') && ' (Saved with DINOv2 for permanent record. Automatic tickets disabled for hybrid — confirm defects manually in the Review queue.)'}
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

const AUDIT_RECOMMENDATION_CLASS = { PASS: 'normal', DEFECT: 'defect', REVIEW: 'uncertain' }
const SAMPLE_QUESTIONS = [
  'How many bottles were inspected today?',
  'What is the overall defect rate?',
  'Which defect type occurs most frequently?',
  'Which inspections require human review?',
  'Generate today\'s quality inspection report.',
]

function AuditPage({ setError }) {
  const [inspections, setInspections]   = useState([])
  const [selectedId, setSelectedId]     = useState('')
  const [audit, setAudit]               = useState(null)
  const [auditing, setAuditing]         = useState(false)
  const [auditError, setAuditError]     = useState('')
  const [auditHistory, setAuditHistory] = useState([]) // [{id, recommendation, timestamp}]

  // Chat state
  const [chatMessages, setChatMessages] = useState([])
  const [chatInput, setChatInput]       = useState('')
  const [chatLoading, setChatLoading]   = useState(false)
  const chatEndRef                      = useRef(null)

  useEffect(() => {
    getInspections({ limit: 200 })
      .then((data) => {
        const rows = (data.items || []).slice().reverse()
        setInspections(rows)
        if (rows.length && !selectedId) setSelectedId(String(rows[0].id))
      })
      .catch((e) => setError(e.message))
  }, [setError])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages])

  async function handleRunAudit() {
    if (!selectedId || auditing) return
    setAuditing(true)
    setAuditError('')
    setAudit(null)
    try {
      const result = await runAudit(selectedId)
      setAudit(result)
      setAuditHistory((h) => [
        { id: selectedId, recommendation: result.audit_recommendation, timestamp: result.audit_timestamp },
        ...h.filter((x) => x.id !== selectedId),
      ].slice(0, 10))
    } catch (e) {
      setAuditError(e.message)
    } finally {
      setAuditing(false)
    }
  }

  async function handleSendMessage(questionOverride) {
    const question = (questionOverride || chatInput).trim()
    if (!question || chatLoading) return
    setChatInput('')
    const userMsg = { role: 'user', text: question, ts: Date.now() }
    setChatMessages((m) => [...m, userMsg])
    setChatLoading(true)
    try {
      const result = await chatWithAssistant(question, selectedId || null)
      setChatMessages((m) => [
        ...m,
        {
          role: 'assistant',
          text: result.answer,
          llm_used: result.llm_used,
          ts: Date.now(),
        },
      ])
    } catch (e) {
      setChatMessages((m) => [
        ...m,
        { role: 'assistant', text: `Error: ${e.message}`, error: true, ts: Date.now() },
      ])
    } finally {
      setChatLoading(false)
    }
  }

  const selectedInspection = inspections.find((r) => String(r.id) === String(selectedId))
  const recClass = audit ? (AUDIT_RECOMMENDATION_CLASS[audit.audit_recommendation] || '') : ''

  return (
    <section className="page-section ai-auditor">
      <div className="section-heading">
        <div>
          <p className="eyebrow">LANGRAPH + OLLAMA</p>
          <h2>AI Quality Auditor</h2>
        </div>
      </div>
      <p className="muted">
        Select a saved inspection to run an AI audit. The auditor detects evidence conflicts,
        evaluates the DINOv2 score against calibrated thresholds, and uses the LLM to generate
        a structured explanation and recommended action.
        Automatic rejection is disabled; the original decision is never changed.
      </p>

      {/* ── Inspection selector + controls ── */}
      <div className="panel audit-controls">
        <div className="live-selectors">
          <label className="live-selector-label">
            Inspection to audit
            <select
              className="live-selector audit-select"
              value={selectedId}
              onChange={(e) => { setSelectedId(e.target.value); setAudit(null); setAuditError('') }}
              disabled={auditing}
            >
              {inspections.length === 0
                ? <option value="">No inspections available</option>
                : inspections.map((r) => (
                    <option key={r.id} value={r.id}>
                      #{r.id} · {r.decision} · score {Number(r.score).toFixed(4)} · {String(r.created_at || '').slice(0, 16)}
                    </option>
                  ))}
            </select>
          </label>
        </div>
        <div className="button-row">
          <button
            className="button primary"
            onClick={handleRunAudit}
            disabled={!selectedId || auditing}
          >
            {auditing ? 'Running AI Audit…' : 'Run AI Audit'}
          </button>
        </div>
        {selectedInspection && (
          <div className="audit-meta">
            <span>ID <strong>{selectedInspection.id}</strong></span>
            <span>Decision <strong className={`live-decision ${selectedInspection.decision}`}>{selectedInspection.decision}</strong></span>
            <span>Score <strong>{Number(selectedInspection.score).toFixed(5)}</strong></span>
            <span>Time <strong>{String(selectedInspection.created_at || '').slice(0, 19).replace('T', ' ')}</strong></span>
          </div>
        )}
        {auditError && <div className="notice error" role="alert">{auditError}</div>}
      </div>

      {/* ── Audit results ── */}
      {audit && (
        <div className="audit-results">
          <div className="audit-grid">
            {/* Decision comparison */}
            <article className="panel audit-decision-panel">
              <div className="panel-heading">
                <div><p className="eyebrow">AUDIT RESULT</p><h3>Recommendation</h3></div>
              </div>
              <div className="audit-decision-row">
                <div className="audit-decision-cell">
                  <p className="eyebrow">ORIGINAL DECISION</p>
                  <span className={`audit-badge live-decision ${audit.original_decision}`}>
                    {String(audit.original_decision || '').toUpperCase()}
                  </span>
                </div>
                <div className="audit-arrow">→</div>
                <div className="audit-decision-cell">
                  <p className="eyebrow">AUDIT RECOMMENDATION</p>
                  <span className={`audit-badge live-decision ${recClass}`}>
                    {audit.audit_recommendation}
                  </span>
                </div>
              </div>
              <div className="audit-source-badge">
                {audit.audit_source === 'llm'
                  ? <span className="audit-source llm">LLM-generated · Ollama</span>
                  : <span className="audit-source rule">Rule-based fallback</span>}
                {audit.requires_human_review && (
                  <span className="audit-source review-flag">Human review required</span>
                )}
              </div>
              <p className="audit-evidence">{audit.evidence_summary}</p>
            </article>

            {/* Conflicts & FPs */}
            <article className="panel">
              <div className="panel-heading">
                <div><p className="eyebrow">EVIDENCE ANALYSIS</p><h3>Conflicts &amp; flags</h3></div>
              </div>
              {audit.conflicts.length === 0 && audit.potential_false_positives.length === 0
                ? <Empty>No conflicts detected. Evidence is consistent.</Empty>
                : <>
                    {audit.conflicts.length > 0 && (
                      <>
                        <p className="audit-label">Conflicts</p>
                        <ul className="audit-list conflict-list">
                          {audit.conflicts.map((c, i) => <li key={i}>{c}</li>)}
                        </ul>
                      </>
                    )}
                    {audit.potential_false_positives.length > 0 && (
                      <>
                        <p className="audit-label">Potential false positives</p>
                        <ul className="audit-list fp-list">
                          {audit.potential_false_positives.map((f, i) => <li key={i}>{f}</li>)}
                        </ul>
                      </>
                    )}
                  </>
              }
            </article>
          </div>

          {/* AI explanation */}
          <article className="panel">
            <div className="panel-heading">
              <div><p className="eyebrow">AI EXPLANATION</p><h3>Analysis</h3></div>
            </div>
            <p className="audit-explanation">{audit.explanation}</p>
            {audit.root_causes.length > 0 && (
              <>
                <p className="audit-label">Hypothetical root causes</p>
                <ul className="audit-list">
                  {audit.root_causes.map((c, i) => <li key={i}>{c}</li>)}
                </ul>
              </>
            )}
          </article>

          {/* Corrective action */}
          <article className="panel audit-action-panel">
            <div className="panel-heading">
              <div><p className="eyebrow">RECOMMENDED ACTION</p><h3>Corrective steps</h3></div>
            </div>
            <p className="audit-corrective-action">{audit.corrective_action}</p>
            {audit.ticket && (
              <div className="audit-ticket-info">
                <p className="audit-label">Existing ticket</p>
                <p>
                  Defect type: <strong>{audit.ticket.defect_type}</strong> ·
                  Severity: <strong>{audit.ticket.severity}</strong> ·
                  Status: <strong>{audit.ticket.status}</strong>
                </p>
              </div>
            )}
            {audit.review && (
              <div className="audit-ticket-info">
                <p className="audit-label">Review record</p>
                <p>
                  Label: <strong>{audit.review.reviewer_label || 'pending'}</strong>
                  {audit.review.reviewed_at && <> · Reviewed at: <strong>{String(audit.review.reviewed_at).slice(0, 16).replace('T', ' ')}</strong></>}
                </p>
              </div>
            )}
          </article>
        </div>
      )}

      {/* ── Audit history ── */}
      {auditHistory.length > 0 && (
        <article className="panel">
          <div className="panel-heading">
            <div><p className="eyebrow">THIS SESSION</p><h3>Audit history</h3></div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Inspection</th><th>Recommendation</th><th>Time</th><th></th></tr>
              </thead>
              <tbody>
                {auditHistory.map((h) => (
                  <tr key={h.id}>
                    <td>#{h.id}</td>
                    <td><span className={`live-decision ${AUDIT_RECOMMENDATION_CLASS[h.recommendation] || ''}`}>{h.recommendation}</span></td>
                    <td>{String(h.timestamp || '').slice(0, 16).replace('T', ' ')}</td>
                    <td>
                      <button className="button secondary" style={{ padding: '4px 10px', fontSize: '12px' }}
                        onClick={() => { setSelectedId(String(h.id)); setAudit(null) }}>
                        Select
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      )}

      {/* ── AI Quality Assistant ── */}
      <article className="panel audit-chat-panel">
        <div className="panel-heading">
          <div><p className="eyebrow">CONVERSATIONAL AI</p><h3>AI Quality Assistant</h3></div>
        </div>
        <p className="muted" style={{ fontSize: '13px', marginBottom: '12px' }}>
          Ask questions about inspection data. Statistics are computed from live records; the LLM explains the results.
          {selectedId && <> Currently contextualised to inspection <strong>#{selectedId}</strong>.</>}
        </p>

        {/* Sample questions */}
        <div className="chat-samples">
          {SAMPLE_QUESTIONS.map((q) => (
            <button key={q} className="chat-sample-btn" onClick={() => handleSendMessage(q)}>
              {q}
            </button>
          ))}
        </div>

        {/* Message thread */}
        <div className="chat-thread" role="log" aria-live="polite">
          {chatMessages.length === 0 && (
            <p className="empty" style={{ margin: '12px 0' }}>No messages yet. Ask a question above or click a suggestion.</p>
          )}
          {chatMessages.map((msg, i) => (
            <div key={i} className={`chat-msg chat-msg-${msg.role}${msg.error ? ' chat-msg-error' : ''}`}>
              <span className="chat-role">{msg.role === 'user' ? 'You' : 'AI Assistant'}</span>
              <p className="chat-text">{msg.text}</p>
              {msg.role === 'assistant' && !msg.error && (
                <span className="chat-source">{msg.llm_used ? 'LLM · Ollama' : 'Computed data (LLM offline)'}</span>
              )}
            </div>
          ))}
          {chatLoading && (
            <div className="chat-msg chat-msg-assistant">
              <span className="chat-role">AI Assistant</span>
              <p className="chat-text chat-thinking">Thinking…</p>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        {/* Input */}
        <div className="chat-input-row">
          <input
            type="text"
            className="chat-input"
            placeholder="Ask about inspections, defect rates, trends…"
            value={chatInput}
            onChange={(e) => setChatInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSendMessage() } }}
            disabled={chatLoading}
            aria-label="Chat question"
          />
          <button
            className="button primary"
            onClick={() => handleSendMessage()}
            disabled={!chatInput.trim() || chatLoading}
          >
            {chatLoading ? '…' : 'Ask'}
          </button>
        </div>
      </article>
    </section>
  )
}

export default Dashboard
