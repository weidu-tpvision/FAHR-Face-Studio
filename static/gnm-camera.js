// Guide the turn in a mirror, then review the unmirrored frame used by GNM.
export function captureSide(side, accept) {
  const dialog = document.createElement('dialog');
  dialog.className = 'side-camera';
  dialog.setAttribute('aria-labelledby', 'side-title');
  dialog.innerHTML = `
    <h2 id="side-title">Turn to your ${side}</h2>
    <p>Center your face, then turn 30–45° to your ${side}. Keep both eyes visible and match your front photo’s expression.</p>
    <div class="side-frame">
      <video muted playsinline autoplay></video>
      <span class="turn-${side}" aria-hidden="true">${side === 'left' ? '←' : '→'}</span>
      <output aria-live="polite"></output>
    </div>
    <img hidden alt="Captured ${side} photo">
    <p role="status"></p>
    <input type="file" accept="image/*" capture="user" hidden>
    <div class="side-actions">
      <button>Cancel</button><button hidden>Retake</button>
      <button class="primary" disabled>Capture in 3s</button>
    </div>`;
  document.body.append(dialog);
  const frame = dialog.querySelector('.side-frame');
  const video = dialog.querySelector('video');
  const seconds = dialog.querySelector('output');
  const status = dialog.querySelector('[role=status]');
  const review = dialog.querySelector('img');
  const native = dialog.querySelector('input');
  const [cancel, retake, action] = dialog.querySelectorAll('button');
  let stream, timer, shot, generation = 0;
  function stop() {
    generation++;
    clearInterval(timer);
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
    seconds.textContent = '';
  }
  function resetPhoto() {
    if (shot) URL.revokeObjectURL(review.src);
    review.removeAttribute('src');
    shot = null;
    review.hidden = retake.hidden = true;
  }
  function close() {
    stop();
    resetPhoto();
    document.removeEventListener('visibilitychange', hide);
    window.removeEventListener('pagehide', close);
    dialog.close();
    dialog.remove();
  }
  function hide() {
    if (document.hidden && !frame.hidden) close();
  }
  function fallback(message) {
    stop();
    frame.hidden = true;
    const phone = document.body.classList.contains('mobile') || navigator.maxTouchPoints > 0;
    status.textContent = message + (phone ? ' Follow the turn instructions in your camera app.' : ' Cancel to choose a photo instead.');
    action.hidden = !phone;
    action.textContent = 'Open camera';
    action.disabled = false;
    action.onclick = () => native.click();
  }
  function preview(file) {
    if (!dialog.open) return;
    stop();
    if (!file || file.size > 20*1024*1024) return fallback('Try a photo under 20 MB.');
    shot = file;
    frame.hidden = true;
    review.src = URL.createObjectURL(file);
    review.hidden = retake.hidden = false;
    dialog.querySelector('h2').textContent = 'Review ' + side + ' photo';
    status.textContent = 'Check that your face is sharp and your chin is in frame.';
    action.textContent = 'Use photo';
    action.disabled = false;
    action.onclick = () => { const selected = shot; close(); accept(selected); };
  }
  native.onchange = () => {
    const file = native.files[0];
    native.value = '';
    if (file) preview(file);
  };
  function countdown() {
    action.disabled = true;
    status.textContent = 'Hold still…';
    let remaining = 3;
    seconds.textContent = remaining;
    timer = setInterval(() => {
      if (--remaining) {
        seconds.textContent = remaining;
        return;
      }
      const canvas = document.createElement('canvas');
      const size = Math.min(video.videoWidth, video.videoHeight);
      if (!size) return fallback('Camera stopped.');
      canvas.width = canvas.height = Math.min(size, 2048);
      canvas.getContext('2d').drawImage(video, (video.videoWidth-size)/2, (video.videoHeight-size)/2,
        size, size, 0, 0, canvas.width, canvas.height);
      stop();
      canvas.toBlob(preview, 'image/jpeg', .95);
    }, 1000);
  }
  async function start() {
    resetPhoto();
    dialog.querySelector('h2').textContent = 'Turn to your ' + side;
    if (!navigator.mediaDevices?.getUserMedia) {
      return fallback('Live preview requires HTTPS or localhost and a supported browser.');
    }
    const token = ++generation;
    frame.hidden = false;
    status.textContent = 'Starting camera…';
    action.disabled = true;
    action.textContent = 'Capture in 3s';
    action.onclick = countdown;
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video:{facingMode:'user', width:{ideal:1920}, height:{ideal:1080}}, audio:false
      });
      if (token !== generation) return media.getTracks().forEach(track => track.stop());
      stream = media;
      for (const track of media.getVideoTracks()) {
        track.onended = () => { if (token === generation) fallback('Camera stopped.'); };
      }
      video.srcObject = media;
      await video.play();
      if (token !== generation) return;
      status.textContent = 'Mirrored preview · The captured photo will be unmirrored.';
      action.disabled = false;
    } catch (error) {
      if (token === generation) fallback(error.name === 'NotAllowedError'
        ? 'Camera permission denied.' : 'Camera unavailable.');
    }
  }
  cancel.onclick = close;
  dialog.oncancel = event => { event.preventDefault(); close(); };
  retake.onclick = start;
  document.addEventListener('visibilitychange', hide);
  window.addEventListener('pagehide', close);
  dialog.showModal();
  start();
  return close;
}
