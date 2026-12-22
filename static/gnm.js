(() => {
  const ui = name => document.getElementById('gnm-' + name);
  const modes = ['landmarks', 'head'];
  const comparison = document.getElementById('compare-photo');
  const editor = ui('studio').querySelector('details');
  if (comparison) {
    editor.addEventListener('toggle', () => {
      if (editor.open) {
        comparison.checked = false;
        ui('results').scrollIntoView({block: 'start'});
      }
    });
  }
  let available = {}, selection, pending = false, viewer, closeCapture;
  const views = document.createElement('div');
  views.id = 'gnm-views';
  views.innerHTML = `
    <div class="gnm-quality" role="group" aria-label="Reconstruction quality">
      <button id="gnm-fast" aria-pressed="true">Fast</button>
      <button id="gnm-high" aria-pressed="false">High Quality</button>
    </div>
    <small id="gnm-quality-note" hidden>ViT Large landmarks · 2K texture · Slower fitting. First use downloads another 1.59 GB to the server.</small>
    <button id="gnm-count" aria-expanded="false" aria-controls="gnm-sides">Photos · 1</button>
    <div id="gnm-sides" hidden>
      <p>Use the selected face as the front view. Add either side or both, turning 30–45° with the same expression and lighting.</p>
      <div class="gnm-slots"></div>
      <small>One person per side photo · Up to 20 MB each. Build sends the photos to this server for fitting.</small>
    </div>`;
  ui('message').before(views);
  let quality = 'fast';
  for (const preset of ['fast', 'high']) {
    ui(preset).onclick = () => {
      if (quality === preset) return;
      ui(quality).setAttribute('aria-pressed', false);
      quality = preset;
      ui(quality).setAttribute('aria-pressed', true);
      ui('quality-note').hidden = quality === 'fast';
      selection.points = null;
      ui('landmarks').setAttribute('aria-pressed', false);
      changedViews();
      draw();
      ui('message').textContent = 'Select landmarks or build the head with this preset.';
    };
  }
  const slots = ['left', 'right'].map(side => {
    const slot = document.createElement('div');
    slot.innerHTML = `<input type="file" id="gnm-${side}" accept="image/jpeg,image/png,image/webp" hidden>
      <div class="slot-heading"><img alt="" hidden><strong>${side === 'left' ? 'Left' : 'Right'} view</strong>
        <button type="button" aria-label="Remove ${side} photo" hidden>Remove</button></div>
      <button type="button" aria-label="Take ${side} photo">Take photo</button>
      <button type="button" aria-label="Choose ${side} photo">Choose photo</button>`;
    views.querySelector('.gnm-slots').append(slot);
    const input = ui(side), [remove, take, pick] = slot.querySelectorAll('button');
    const preview = slot.querySelector('img');
    let file;
    function set(next) {
      if (file) URL.revokeObjectURL(preview.src);
      file = next;
      input.value = '';
      preview.hidden = remove.hidden = !file;
      if (file) preview.src = URL.createObjectURL(file);
      else preview.removeAttribute('src');
    }
    take.onclick = async () => {
      const target = selection;
      if (document.getElementById('btn-webcam-toggle').disabled) {
        ui('message').textContent = 'Finish the camera request first.';
        return;
      }
      try {
        const {captureSide} = await import('/static/gnm-camera.js');
        if (selection !== target || pending) return;
        window.gnmStopLive?.();
        window.dispatchEvent(new Event('gnm-before-live'));
        closeCapture?.();
        closeCapture = captureSide(side, photo => {
          if (target !== selection) return;
          set(photo);
          changedViews();
        });
      } catch (error) {
        ui('message').textContent = 'Camera unavailable. Choose a photo instead.';
      }
    };
    pick.onclick = () => input.click();
    input.onchange = () => {
      const next = input.files[0];
      if (!next) return;
      if (next.size > 20*1024*1024) {
        input.value = '';
        ui('message').textContent = 'Each photo must be 20 MB or smaller.';
        return;
      }
      set(next);
      changedViews();
    };
    remove.onclick = () => { set(null); changedViews(); };
    return {set, get file() { return file; }};
  });
  const photos = () => slots.map(slot => slot.file).filter(Boolean);
  function expand(open) {
    ui('sides').hidden = !open;
    ui('count').setAttribute('aria-expanded', open);
  }
  ui('count').onclick = () => expand(ui('sides').hidden);
  function changedViews() {
    viewer?.clear();
    selection.hasHead = false;
    ui('head').textContent = 'Build 3D head';
    ui('head').setAttribute('aria-pressed', false);
    ui('model').hidden = true;
    ui('photo').hidden = false;
    ui('message').textContent = 'Build the head to apply your photo selection.';
    refresh();
  }
  function refresh() {
    for (const mode of modes) ui(mode).disabled = pending || !selection || !available[mode];
    views.hidden = !selection || !available.head;
    ui('count').textContent = 'Photos · ' + (1 + photos().length);
    for (const button of views.querySelectorAll('button,input')) button.disabled = pending;
  }
  fetch('/api/gnm/status').then(r => r.json()).then(status => {
    available = status;
    document.getElementById('gnm').hidden = !status.landmarks;
    refresh();
  }).catch(() => {}); // Optional on older servers.

  function draw() {
    const {image, face, points} = selection;
    const [x,y,w,h] = face.bbox;
    const canvas = ui('overlay'), ctx = canvas.getContext('2d');
    const scale = canvas.width / (Math.max(w,h) * 1.35);
    const dx = canvas.width/2 - (x+w/2)*scale;
    const dy = canvas.height/2 - (y+h/2)*scale;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(image, dx, dy, image.naturalWidth*scale, image.naturalHeight*scale);
    ui('alpha').parentElement.hidden = !points;
    if (!points) return;
    ctx.save();
    ctx.globalAlpha = Number(ui('alpha').value);
    ctx.fillStyle = '#67e8f9';
    ctx.strokeStyle = '#083344';
    for (const [px,py] of points) {
      ctx.beginPath();
      ctx.arc(px*scale+dx, py*scale+dy, 2.8, 0, Math.PI*2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }
  ui('alpha').oninput = draw;
  window.gnmSelect = (face, idx, image) => {
    if (face && selection?.face === face) return;
    closeCapture?.();
    closeCapture = null;
    selection = face ? {face, image} : null;
    slots.forEach(slot => slot.set(null));
    expand(false);
    viewer?.clear();
    if (comparison) {
      comparison.checked = false;
      editor.open = false;
      ui('head').textContent = 'Build 3D head';
      for (const mode of modes) ui(mode).setAttribute('aria-pressed', false);
    }
    ui('model').hidden = true;
    ui('photo').hidden = !face;
    if (face) draw();
    ui('face').textContent = face ? '· Face ' + (idx+1) : '';
    ui('message').textContent = face ? '' : 'Analyze a portrait to begin.';
    refresh();
  };
  window.gnmSelect(null);

  function displayResult(mode) {
    if (comparison) {
      ui('model').hidden = mode !== 'head';
      if (selection.hasHead) ui('head').textContent = '3D head';
      for (const name of modes) ui(name).setAttribute('aria-pressed', name === mode);
    }
    ui('photo').hidden = !ui('preview').hidden;
    draw();
    const count = 1 + photos().length;
    ui('message').textContent = mode === 'head'
      ? `${ui(quality).textContent} · ${count} photo${count > 1 ? 's' : ''} · Attention uses the front view` : '729 landmarks predicted';
  }

  async function run(mode) {
    const target = selection;
    if (comparison) {
      if (mode === 'landmarks') window.gnmStopLive?.();
      if (mode === 'head' ? target.hasHead : target.points) return displayResult(mode);
    }
    pending = true;
    refresh();
    ui('message').textContent = mode === 'head'
      ? 'Fitting the head and blending textures on the server… This can take several minutes.'
      : 'Predicting 729 landmarks…';
    try {
      if (mode === 'head' && !viewer) {
        const three = await import('/api/gnm/viewer/three.module.min.js');
        viewer = createViewer(three);
      }
      if (selection !== target) return;
      const [x,y,w,h] = target.face.bbox;
      const body = new FormData();
      body.append('file', await (await fetch(target.image.src)).blob(), 'portrait.jpg');
      if (selection !== target) return;
      if (mode === 'head') for (const photo of photos()) body.append('sides', photo, 'side');
      const response = await fetch('/api/gnm/' + mode + '?' + new URLSearchParams({x,y,w,h,quality}),
                                   {method:'POST', body});
      const result = await response.json();
      if (selection !== target) return;
      if (!response.ok) throw new Error(result.detail);
      if (mode === 'head') {
        const image = new Image();
        image.src = result.texture.png;
        await image.decode();
        if (selection !== target) return;
        viewer.show(result, image);
        expand(false);
        target.hasHead = true;
        ui('model').hidden = false;
      } else {
        target.points = result.points;
      }
      displayResult(mode);
    } catch (error) {
      if (selection === target) ui('message').textContent = error.message;
    } finally {
      pending = false;
      refresh();
    }
  }
  for (const mode of modes) ui(mode).onclick = () => run(mode);

  function createViewer(T) {
    const canvas = ui('canvas');
    const renderer = new T.WebGLRenderer({canvas, antialias:true});
    renderer.setSize(900,900,false);
    renderer.setClearColor(0x020617);
    const scene = new T.Scene();
    const camera = new T.OrthographicCamera(-1,1,1,-1,.01,20);
    camera.position.z = 4;
    const light = new T.DirectionalLight(0xfff4ea, 2.4);
    light.position.set(-2,3,4);
    scene.add(light, new T.HemisphereLight(0xe0f2fe,0x737bbd,1.5));
    const rim = new T.DirectionalLight(0xc9e6ff, 1.25);
    rim.position.set(3, 1, -2);
    scene.add(rim);
    const material = new T.MeshStandardMaterial({color:0xb8cee4, side:T.DoubleSide});
    const baseColor = material.color.clone();
    let mesh;
    let photoLayer, heatLayer, syncPhoto;
    let live;
    window.gnmStopLive = () => live?.stop();
    window.addEventListener('pagehide', window.gnmStopLive);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) window.gnmStopLive();
    });
    const render = () => renderer.render(scene,camera);
    function clear() {
      window.gnmStopLive();
      ui('attention').hidden = true;
      ui('heat').onchange = ui('opacity').oninput = null;
      material.color.copy(baseColor);
      material.vertexColors = false;
      material.needsUpdate = true;
      ui('live').hidden = true;
      ui('start').onclick = null;
      ui('center').onclick = null;
      ui('studio').hidden = true;
      ui('sliders').replaceChildren();
      ui('original').onclick = null;
      ui('export-status').textContent = '';
      if (!mesh) return;
      for (const layer of mesh.children) {
        layer.geometry.dispose();
        layer.material.map?.dispose();
        layer.material.dispose();
      }
      photoLayer = heatLayer = syncPhoto = null;
      scene.remove(mesh);
      mesh.geometry.dispose();
      mesh = null;
      render();
    }
    function reset() {
      mesh.rotation.set(Math.PI,0,0,'YXZ');
      camera.zoom = 1;
      camera.updateProjectionMatrix();
      render();
    }
    ui('reset').onclick = reset;
    function appearance() {
      material.wireframe = ui('wire').checked;
      ui('texture').disabled = material.wireframe;
      photoLayer.visible = ui('texture').checked && !material.wireframe;
      material.color.set(photoLayer.visible ? 0xffffff : baseColor);
      if (material.vertexColors !== photoLayer.visible) {
        material.vertexColors = photoLayer.visible;
        material.needsUpdate = true;
      }
      if (heatLayer) heatLayer.material.wireframe = material.wireframe;
      render();
    }
    ui('wire').onchange = ui('texture').onchange = appearance;
    function setupTexture({indices, uv, skin: rgb}, image, enamel) {
      // Separate corners preserve Google's UV seams without changing mesh indices
      // used by animation, FAHR projection and geometry-only exports.
      const geometry = new T.BufferGeometry();
      const corners = new T.BufferAttribute(new Float32Array(indices.length*3), 3);
      const source = mesh.geometry.getAttribute('position');
      const normals = mesh.geometry.getAttribute('normal');
      const high = quality === 'high';
      const cornerNormals = high ? new T.BufferAttribute(new Float32Array(indices.length*3),3) : null;
      if (high) geometry.setAttribute('normal', cornerNormals);
      geometry.setAttribute('position', corners);
      geometry.setAttribute('uv', new T.Uint16BufferAttribute(uv, 2, true));
      syncPhoto = () => {
        for (let i=0; i<indices.length; i++) {
          corners.copyAt(i, source, indices[i]);
          if (high) cornerNormals.copyAt(i, normals, indices[i]);
        }
        corners.needsUpdate = true;
        if (high) cornerNormals.needsUpdate = true;
      };
      syncPhoto();
      const skin = new T.Color().setRGB(...rgb.map(channel => channel/255), T.SRGBColorSpace);
      const colors = new T.BufferAttribute(new Float32Array(source.count*3), 3);
      for (let i=0; i<source.count; i++) skin.toArray(colors.array,3*i);
      const ivory = new T.Color(0xe4dfd4);
      for (const i of enamel) ivory.toArray(colors.array,3*i);
      mesh.geometry.setAttribute('color', colors);
      const map = new T.Texture(image);
      map.flipY = false;
      map.colorSpace = T.SRGBColorSpace;
      map.needsUpdate = true;
      const options = {map, transparent:true, depthWrite:false, side:T.DoubleSide};
      // Retain some of the original exposure while letting light follow the rotating mesh.
      const surface = high ? new T.MeshStandardMaterial({...options,
        color:new T.Color(.48,.48,.48), roughness:.74,
        emissive:0xffffff, emissiveIntensity:.52, emissiveMap:map
      }) : new T.MeshBasicMaterial(options);
      photoLayer = new T.Mesh(geometry, surface);
      photoLayer.renderOrder = 1;
      mesh.add(photoLayer);
      appearance();
    }
    const pointers = new Map();
    const distance = () => {
      const [a, b] = pointers.values();
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    function zoom(factor) {
      camera.zoom = T.MathUtils.clamp(camera.zoom * factor, .5, 6);
      camera.updateProjectionMatrix();
      render();
    }
    canvas.onpointerdown = e => {
      if (live || !mesh) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, e);
    };
    canvas.onlostpointercapture = e => pointers.delete(e.pointerId);
    canvas.onpointermove = e => {
      const previous = pointers.get(e.pointerId);
      if (live || !mesh || !previous) return;
      const before = pointers.size === 2 ? distance() : 0;
      pointers.set(e.pointerId, e);
      if (pointers.size > 1) {
        if (before > 0) zoom(distance() / before);
        return;
      }
      mesh.rotation.y += (e.clientX - previous.clientX)*.01;
      mesh.rotation.x += (e.clientY - previous.clientY)*.01;
      render();
    };
    canvas.onwheel = e => {
      e.preventDefault();
      zoom(Math.exp(-e.deltaY*.001));
    };
    function setupExpressions(geometry, offsets) {
      const position = geometry.getAttribute('position');
      const base = position.array.slice();
      const controls = Object.entries(offsets).map(([name, delta]) => {
        const label = document.createElement('label');
        label.className = 'text-sm text-slate-200';
        const percent = document.createElement('span');
        percent.className = 'float-right text-xs text-cyan-300';
        const input = document.createElement('input');
        input.type = 'range';
        input.value = 0;
        input.className = 'block w-full mt-1 cursor-pointer';
        input.setAttribute('aria-label', name);
        input.oninput = blend;
        label.append(percent, name, input);
        ui('sliders').append(label);
        return {name, input, percent, delta};
      });
      function blend() {
        const total = controls.reduce((sum,c) => sum + c.input.valueAsNumber, 0);
        position.array.set(base);
        for (const {input, percent, delta} of controls) {
          percent.textContent = input.value + '%';
          if (!input.valueAsNumber) continue;
          const factor = input.valueAsNumber / Math.max(100,total) * 1e-6;
          for (let i=0; i<base.length; i++) position.array[i] += factor * delta[i];
        }
        position.needsUpdate = true;
        geometry.computeVertexNormals();
        syncPhoto();
        geometry.computeBoundingSphere();
        ui('export-status').textContent = '';
        render();
      }
      ui('original').onclick = () => {
        for (const {input} of controls) input.value = 0;
        blend();
      };
      ui('studio').hidden = false;
      setupLive(controls, blend);
      blend();
    }

    function setupLive(controls, blend) {
      const status = text => ui('live-status').textContent = text;
      ui('live').hidden = false;
      status('One face · Camera stays in this browser · No recording');
      ui('start').onclick = async () => {
        if (live) return live.stop();
        if (document.getElementById('btn-webcam-toggle').disabled) {
          status('Finish the snapshot camera request first.');
          return;
        }
        window.dispatchEvent(new Event('gnm-before-live'));
        const controller = new AbortController();
        const saved = controls.map(c => c.input.value);
        const orientation = mesh.quaternion.clone();
        const motion = new T.Quaternion();
        let origin;
        function setActive(active) {
          ui('start').textContent = active ? 'Stop live animation' : 'Start live animation';
          ui('start').classList.toggle('bg-rose-700', active);
          ui('start').classList.toggle('bg-teal-700', !active);
          ui('center').hidden = ui('preview').hidden = !active;
          ui('photo').hidden = active;
          ui('reset').disabled = ui('original').disabled = active;
          for (const c of controls) c.input.disabled = active;
        }
        function stop(message = 'Camera off · Manual settings restored') {
          if (controller.signal.aborted) return;
          controller.abort();
          live = null;
          setActive(false);
          mesh.quaternion.copy(orientation);
          controls.forEach((c,i) => c.input.value = saved[i]);
          blend();
          status(message);
        }
        function animate(weights, data) {
          const q = new T.Quaternion();
          if (data) {
            const matrix = new T.Matrix4().fromArray(data);
            q.setFromRotationMatrix(new T.Matrix4().extractRotation(matrix)).normalize();
            // Reflect yaw and roll to follow the mirrored video preview.
            q.y *= -1;
            q.z *= -1;
            origin ??= q.clone().invert();
            q.multiply(origin);
          }
          motion.slerp(q, .38);
          mesh.quaternion.copy(motion).multiply(orientation);
          for (const {input,name} of controls) {
            const amount = (weights[name] || 0) * 100;
            const current = input.valueAsNumber;
            input.value = Math.abs(amount-current) < 2 ? amount : current + .55*(amount-current);
          }
          blend();
        }
        live = {stop};
        ui('center').onclick = () => { origin = null; };
        setActive(true);
        try {
          const {track} = await import('/static/gnm-live.js');
          if (!controller.signal.aborted) {
            await track(ui('video'), controller.signal, animate, status, stop);
          }
        } catch (error) {
          stop(error.name === 'NotAllowedError' ? 'Camera permission denied.' : error.message);
        }
      };
    }

    function setupAttention(result, face) {
      if (!result.camera || !face.image_to_crop || !face.attention_heatmap_b64) return;
      const target = mesh;
      const toggle = ui('heat'), opacity = ui('opacity'), note = ui('heat-note');
      const description = 'Attention from the front photo follows the visible facial surface during animation.';
      ui('attention').hidden = false;
      toggle.checked = toggle.disabled = false;
      opacity.disabled = true;
      note.textContent = description;
      let samples;
      function paint() {
        const enabled = toggle.checked;
        opacity.disabled = !enabled;
        ui('percent').textContent = opacity.value + '%';
        if (enabled && !heatLayer) {
          const geometry = new T.BufferGeometry();
          geometry.setIndex(target.geometry.index);
          geometry.setAttribute('position', target.geometry.getAttribute('position'));
          const colors = new T.BufferAttribute(new Float32Array(result.vertices.length/3*4),4);
          for (const {index,color} of samples) {
            colors.setXYZW(index,color.r,color.g,color.b,1);
          }
          geometry.setAttribute('color', colors);
          heatLayer = new T.Mesh(geometry, new T.MeshBasicMaterial({
            vertexColors:true, transparent:true, depthWrite:false, side:T.DoubleSide,
            wireframe:material.wireframe
          }));
          heatLayer.renderOrder = 2;
          target.add(heatLayer);
        }
        if (heatLayer) {
          heatLayer.visible = enabled;
          heatLayer.material.opacity = opacity.valueAsNumber/100;
        }
        render();
      }
      opacity.oninput = paint;
      toggle.onchange = async () => {
        if (!samples) {
          toggle.disabled = true;
          note.textContent = 'Mapping attention to visible facial surfaces…';
          try {
            const {attentionColors} = await import('/static/gnm-attention.js');
            samples = await attentionColors(T, result, face);
          } catch (error) {
            if (mesh === target) {
              toggle.checked = toggle.disabled = false;
              note.textContent = 'Projection unavailable. ' + error.message;
            }
            return;
          }
          if (mesh !== target) return;
          toggle.disabled = false;
          note.textContent = description;
        }
        paint();
      };
    }

    async function download(format) {
      const target = mesh;
      const snapshot = new T.Mesh(mesh.geometry.clone(), material.clone());
      snapshot.material.wireframe = false;
      snapshot.geometry.deleteAttribute('color');
      snapshot.material.vertexColors = false;
      snapshot.material.color.copy(baseColor);
      snapshot.geometry.rotateX(Math.PI);
      snapshot.name = 'GNM Head';
      try {
        let data;
        if (format === 'glb') {
          const {GLTFExporter} = await import('/api/gnm/viewer/GLTFExporter.js');
          data = await new GLTFExporter().parseAsync(snapshot, {binary:true});
        } else {
          const {OBJExporter} = await import('/api/gnm/viewer/OBJExporter.js');
          data = new OBJExporter().parse(snapshot);
        }
        if (mesh !== target) return;
        const link = document.createElement('a');
        const type = format === 'glb' ? 'model/gltf-binary' : 'text/plain';
        link.href = URL.createObjectURL(new Blob([data], {type}));
        link.download = 'gnm-head.' + format;
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
        ui('export-status').textContent = 'Prepared ' + link.download;
      } catch (error) {
        if (mesh === target) ui('export-status').textContent = 'Export failed. ' + error.message;
      } finally {
        snapshot.geometry.dispose();
        snapshot.material.dispose();
      }
    }
    ui('obj').onclick = () => download('obj');
    ui('glb').onclick = () => download('glb');

    function show(result, image) {
      const {vertices, triangles, offsets} = result;
      clear();
      rim.visible = quality === 'high';
      material.roughness = rim.visible ? .7 : 1;
      renderer.setSize(rim.visible ? 1440 : 900, rim.visible ? 1440 : 900, false);
      const geometry = new T.BufferGeometry();
      geometry.setAttribute('position', new T.Float32BufferAttribute(vertices,3));
      geometry.setIndex(triangles);
      geometry.center();
      geometry.computeBoundingSphere();
      geometry.computeVertexNormals();
      mesh = new T.Mesh(geometry,material);
      mesh.scale.setScalar(.95/geometry.boundingSphere.radius);
      scene.add(mesh);
      setupTexture(result.texture, image, result.enamel || []);
      reset();
      setupAttention(result, selection.face);
      if (offsets) setupExpressions(geometry, offsets);
    }
    return {show, clear};
  }
})();
