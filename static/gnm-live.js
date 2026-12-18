const assets = '/static/gnm-live-assets/';

async function createTracker() {
  const {FilesetResolver, FaceLandmarker} = await import(assets + 'vision.js');
  const files = await FilesetResolver.forVisionTasks(assets + 'wasm');
  return FaceLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: assets + 'face_landmarker.task'},
    runningMode: 'VIDEO',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true
  });
}

export function expressionWeights(categories) {
  const scores = Object.fromEntries(categories.map(c => [c.categoryName, c.score]));
  const score = name => scores[name] || 0;
  const pair = name => (score(name + 'Left') + score(name + 'Right')) / 2;
  const gain = (v, floor = .08) => Math.min(1, Math.max(0, (v-floor) / (.85-floor)));
  return {
    Smile: gain(pair('mouthSmile')),
    Surprise: gain(Math.max(score('jawOpen'), score('browInnerUp') * .7)),
    Pucker: gain(Math.max(score('mouthPucker'), score('mouthFunnel')), .18),
    Frown: gain(pair('mouthFrown') * 1.6),
    'Left wink': gain(score('eyeBlinkLeft'), .15),
    'Right wink': gain(score('eyeBlinkRight'), .15)
  };
}

export async function track(video, signal, onFrame, status, stop) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw Error('Camera access requires localhost or HTTPS and a supported browser.');
  }
  status('Loading local tracker…');
  let tracker;
  try {
    tracker = await createTracker();
  } catch {
    throw Error('Tracker unavailable. Run python setup_gnm_live.py and refresh.');
  }
  if (signal.aborted) { tracker.close(); return; }
  let frame, stream;
  signal.addEventListener('abort', () => {
    cancelAnimationFrame(frame);
    stream?.getTracks().forEach(t => t.stop());
    video.pause();
    video.srcObject = null;
    tracker.close();
  }, {once:true});

  status('Waiting for camera permission…');
  stream = await navigator.mediaDevices.getUserMedia({
    video:{facingMode:'user', width:{ideal:640}, height:{ideal:480}}, audio:false
  });
  if (signal.aborted) { stream.getTracks().forEach(t => t.stop()); return; }
  stream.getVideoTracks()[0].onended = () => stop('Camera disconnected.');
  video.srcObject = stream;
  await video.play();
  if (signal.aborted) return;

  let lastTime = -1, lastFrame = 0, lastSeen = 0, frames = 0, period = 0;
  function tick(now) {
    if (signal.aborted) return;
    frame = requestAnimationFrame(tick);
    if (video.readyState < 2 || lastTime === video.currentTime || now-lastFrame < 40) return;
    lastTime = video.currentTime;
    lastFrame = now;
    try {
      const result = tracker.detectForVideo(video, now);
      const scores = result.faceBlendshapes[0]?.categories;
      const matrix = result.facialTransformationMatrixes[0]?.data;
      if (!scores || !matrix) {
        if (now-lastSeen > 300) {
          status('Looking for a face…');
          onFrame({}, null);
          period = frames = 0;
        }
        return;
      }
      lastSeen = now;
      onFrame(expressionWeights(scores), matrix);
      if (!period) { period = now; status('Tracking · Face forward to recenter'); }
      frames++;
      if (now-period >= 1000) {
        status('Tracking · ' + Math.round(1000*frames/(now-period)) + ' fps');
        frames = 0;
        period = now;
      }
    } catch (error) {
      stop('Tracking stopped. ' + error.message);
    }
  }
  frame = requestAnimationFrame(tick);
}
