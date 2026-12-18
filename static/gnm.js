(() => {
  const ui = name => document.getElementById('gnm-' + name);
  const modes = ['landmarks', 'head'];
  let available = {}, selection, pending = false, viewer;
  function refresh() {
    for (const mode of modes) ui(mode).disabled = pending || !selection || !available[mode];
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
    selection = face ? {face, image} : null;
    viewer?.clear();
    ui('model').hidden = ui('photo').hidden = true;
    ui('face').textContent = face ? '· Face ' + (idx+1) : '';
    ui('message').textContent = face ? '' : 'Analyze a portrait to begin.';
    refresh();
  };
  window.gnmSelect(null);

  async function run(mode) {
    const target = selection;
    pending = true;
    refresh();
    ui('message').textContent = mode === 'head'
      ? 'Building the 3D head locally… First use may take several minutes.'
      : 'Predicting 729 landmarks locally…';
    try {
      if (mode === 'head' && !viewer) {
        const three = await import('/api/gnm/viewer/three.module.min.js');
        viewer = createViewer(three);
      }
      if (selection !== target) return;
      const [x,y,w,h] = target.face.bbox;
      const body = new FormData();
      body.append('file', await (await fetch(target.image.src)).blob(), 'portrait.jpg');
      const response = await fetch('/api/gnm/' + mode + '?' + new URLSearchParams({x,y,w,h}),
                                   {method:'POST', body});
      const result = await response.json();
      if (selection !== target) return;
      if (!response.ok) throw new Error(result.detail);
      if (mode === 'head') {
        ui('model').hidden = false;
        viewer.show(result);
      } else {
        target.points = result.points;
      }
      ui('photo').hidden = false;
      draw();
      ui('message').textContent = mode === 'head' ? 'Estimated 3D geometry · single view' : '729 landmarks predicted';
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
    const material = new T.MeshStandardMaterial({color:0xb8cee4, side:T.DoubleSide});
    let mesh;
    const render = () => renderer.render(scene,camera);
    function clear() {
      ui('studio').hidden = true;
      ui('sliders').replaceChildren();
      ui('original').onclick = null;
      ui('export-status').textContent = '';
      if (!mesh) return;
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
    ui('wire').onchange = e => { material.wireframe = e.target.checked; render(); };
    canvas.onpointerdown = e => canvas.setPointerCapture(e.pointerId);
    canvas.onpointermove = e => {
      if (!mesh || !canvas.hasPointerCapture(e.pointerId)) return;
      mesh.rotation.y += e.movementX*.01;
      mesh.rotation.x += e.movementY*.01;
      render();
    };
    canvas.onwheel = e => {
      e.preventDefault();
      camera.zoom = T.MathUtils.clamp(camera.zoom * Math.exp(-e.deltaY*.001), .5, 6);
      camera.updateProjectionMatrix();
      render();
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
        return {input, percent, delta};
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
        geometry.computeBoundingSphere();
        ui('export-status').textContent = '';
        render();
      }
      ui('original').onclick = () => {
        for (const {input} of controls) input.value = 0;
        blend();
      };
      ui('studio').hidden = false;
      blend();
    }

    async function download(format) {
      const target = mesh;
      const snapshot = new T.Mesh(mesh.geometry.clone(), material.clone());
      snapshot.material.wireframe = false;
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

    function show({vertices, triangles, offsets}) {
      clear();
      const geometry = new T.BufferGeometry();
      geometry.setAttribute('position', new T.Float32BufferAttribute(vertices,3));
      geometry.setIndex(triangles);
      geometry.center();
      geometry.computeBoundingSphere();
      geometry.computeVertexNormals();
      mesh = new T.Mesh(geometry,material);
      mesh.scale.setScalar(.95/geometry.boundingSphere.radius);
      scene.add(mesh);
      reset();
      if (offsets) setupExpressions(geometry, offsets);
    }
    return {show, clear};
  }
})();
