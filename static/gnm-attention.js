// Project the original, uncentered GNM mesh into FAHR's eye-aligned crop.
// Index candidate vertices in small tiles to test visibility at their exact
// coordinates, without fixing the depth test to a particular image resolution.
export function visibleSamples({vertices, triangles, camera, face_vertices}, transform) {
  const tiles = 32;
  const bins = Array.from({length:tiles*tiles}, () => []);
  const points = [];
  const [a,b] = transform;
  for (let i=0; i<vertices.length; i+=3) {
    const z = vertices[i+2];
    const x = camera[0][0]*vertices[i]/z + camera[0][2];
    const y = camera[1][1]*vertices[i+1]/z + camera[1][2];
    points.push({index:i/3, u:a[0]*x+a[1]*y+a[2], v:b[0]*x+b[1]*y+b[2], z});
  }
  const tile = x => Math.floor(x*tiles);
  const candidates = [];
  for (const index of face_vertices) {
    const p = points[index];
    if (p.z <= 0 || !(p.u>=0 && p.u<1 && p.v>=0 && p.v<1)) continue;
    bins[tile(p.v)*tiles+tile(p.u)].push(p);
    candidates.push(p);
  }
  for (let i=0; i<triangles.length; i+=3) {
    const p=points[triangles[i]], q=points[triangles[i+1]], r=points[triangles[i+2]];
    if (Math.min(p.z,q.z,r.z)<=0) continue;
    const dx=q.u-p.u, dy=q.v-p.v, ex=r.u-p.u, ey=r.v-p.v;
    const det = dx*ey-dy*ex;
    if (Math.abs(det)<1e-12) continue;
    const x0=Math.max(0,tile(Math.min(p.u,q.u,r.u)));
    const x1=Math.min(tiles-1,tile(Math.max(p.u,q.u,r.u)));
    const y0=Math.max(0,tile(Math.min(p.v,q.v,r.v)));
    const y1=Math.min(tiles-1,tile(Math.max(p.v,q.v,r.v)));
    for (let y=y0; y<=y1; y++) {
      for (let x=x0; x<=x1; x++) {
        for (const s of bins[y*tiles+x]) {
          if (s.hidden) continue;
          const u=s.u-p.u, v=s.v-p.v;
          const wq=(u*ey-v*ex)/det, wr=(v*dx-u*dy)/det, wp=1-wq-wr;
          if (Math.min(wp,wq,wr)<-1e-7) continue;
          // Perspective-correct depth in metres, with a 0.1 mm tolerance.
          if (1/(wp/p.z+wq/q.z+wr/r.z) < s.z-.0001) s.hidden=true;
        }
      }
    }
  }
  return candidates.filter(p => !p.hidden);
}

export async function attentionColors(T, result, face) {
  const image = new Image();
  image.src = face.attention_heatmap_b64;
  await image.decode();
  const canvas = document.createElement('canvas');
  const w = canvas.width = image.naturalWidth;
  const h = canvas.height = image.naturalHeight;
  const context = canvas.getContext('2d');
  context.drawImage(image,0,0);
  const pixels = context.getImageData(0,0,w,h).data;
  const samples = visibleSamples(result,face.image_to_crop);
  if (!samples.length) throw Error('No visible face surface in the aligned crop.');
  for (const sample of samples) {
    const offset = (Math.floor(sample.v*h)*w+Math.floor(sample.u*w))*4;
    sample.color = new T.Color().setRGB(pixels[offset]/255,pixels[offset+1]/255,
                                       pixels[offset+2]/255,T.SRGBColorSpace);
  }
  return samples;
}
