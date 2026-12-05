// The 3D world behind the portfolio. One place, eight camera shots: the goggle on a summit above the
// Loveland ski area at first light. Everything that looks the same from any camera was made in Blender
// (blender/build_scene.py): the terrain mesh from public elevation data, its colour, first-light and blue-hour
// lighting bakes, the sky, the summit set, the sun's calibrated direction, colour and strength, and the exposure.
// The browser draws what responds to the visitor: the goggle and its shadow, the camera, the data overlays,
// spindrift, the lens view. Scroll position (one viewport per stop) drives the camera and every state below.
// The subject of each shot is framed into the fixed #zone rectangle so it never shares space with the text.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'https://cdn.jsdelivr.net/npm/meshoptimizer@1.3.0/meshopt_decoder.mjs';   // matches the encoder that packed Blender's meshes (reads older files too)
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { MeshSurfaceSampler } from 'three/addons/math/MeshSurfaceSampler.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import GLB_B64 from './goggle-model.js';

const doc = document.documentElement;
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SMALL = Math.min(innerWidth, innerHeight) < 700;
const canvas = document.getElementById('gl');
const zoneEl = document.getElementById('zone');
const STOPS = document.querySelectorAll('.panel').length;      // 0 intro, 1..6 work, 7 contact
// The film: frames rendered in Blender Cycles along this page's own camera path (blender/film), kept for reuse.
// Off by default (stepping through frames feels rough next to the live scene); ?film turns it on. Phones get the 1024 px set.
const FILM_SET = Math.min(innerWidth, innerHeight) < 700 || innerWidth < 900 ? 'm' : 'd';
const filmP = new URLSearchParams(location.search).has('film') ? fetch('assets/film.json').then((r) => (r.ok ? r.json() : null)).catch(() => null) : Promise.resolve(null);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };
const lerp = (a, b, t) => a + (b - a) * t;
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const hash = (x, y = 0, z = 0) => { const s = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453; return s - Math.floor(s); };
function vnoise(x, y, z = 0) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z), xf = x - xi, yf = y - yi, zf = z - zi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), w = zf * zf * (3 - 2 * zf);
  const c = (a, b, d) => hash(xi + a, yi + b, zi + d);
  return lerp(lerp(lerp(c(0, 0, 0), c(1, 0, 0), u), lerp(c(0, 1, 0), c(1, 1, 0), u), v), lerp(lerp(c(0, 0, 1), c(1, 0, 1), u), lerp(c(0, 1, 1), c(1, 1, 1), u), v), w);
}
const fbm = (x, y, z = 0) => { let a = 0.5, s = 0; for (let i = 0; i < 4; i++) { s += a * vnoise(x, y, z); x *= 2.03; y *= 2.03; z *= 2.03; a *= 0.5; } return s; };

// ---------------------------------------------------------------- art direction (tuned by render, see tools/)
const ART = {
  aerial: { R: 21.5, yaw: 3.3, pitch: 0.74 },        // the aerial's centre comes from Blender (world.json)
  haze: 1.0,                                          // multiplier on Blender's haze density, for matching the stills
  dusk: 0.22,                                         // how far the exposure opens at blue hour (fraction of the sky's drop)
  ride: false,                                        // chase-camera ride down the run between stops 5 and 6: off, the 15 m elevation data turns to blobs that close
  run: 'Zip Basin Street',                           // the line drawn in ember and ridden between stops 5 and 6: the steepest long, straight run in the data
  riderTurn: -0.5,                                  // the rider looks a little right of the goggle's rest pose, down into the ski area
  S: 6,                                               // goggle scale: the product is shot as a close-up, the range is the backdrop
};

let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: 'high-performance' }); } catch (e) { renderer = null; }
if (renderer) boot().catch((e) => { console.warn('world failed', e); doc.classList.add('no-gl'); }); else doc.classList.add('no-gl');

function loadImage(url) { return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; }); }

// Shared sky: Blender's own sky renders (first light and blue hour), stored as equirectangular images.
// Values are sqrt-encoded radiance; uSkyK holds each image's scale times the exposure Blender metered.
const SKY_GLSL = /* glsl */`
uniform vec3 uSun; uniform float uDusk; uniform sampler2D tSkyA, tSkyB; uniform vec2 uSkyK, uPano;
vec3 skyTex(sampler2D t, vec3 d, float k){
  float az = degrees(atan(d.x, -d.z));
  float u = fract((az - uPano.x) / uPano.y);
  float v = .5 + asin(clamp(d.y, -1., 1.)) / 3.14159265;
  vec3 e = texture2D(t, vec2(u, clamp(v, .002, .998))).rgb; return e * e * k;
}
vec3 skyBase(vec3 d){ return mix(skyTex(tSkyA, d, uSkyK.x), skyTex(tSkyB, d, uSkyK.y), uDusk); }`;
const NOISE_GLSL = /* glsl */`
float h21(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y); }
float fb(vec2 p){ float a=.5,s=0.; for(int i=0;i<4;i++){ s+=a*vn(p); p=p*2.03+7.1; a*=.5; } return s; }`;

async function boot() {
  renderer.toneMapping = THREE.AgXToneMapping;            // the view transform Blender rendered with
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 700);
  const U = { uSun: { value: V(0, 1, 0) }, uDusk: { value: 0 } };       // shared by sky, terrain and the dust

  // ---------------------------------------------------------------- data (all written by Blender)
  const tl = new THREE.TextureLoader();
  const ld = (url, srgb, mips = true) => new Promise((res, rej) => tl.load(url, (t) => { t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.anisotropy = 8;
    if (!mips) { t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; } res(t); }, undefined, rej));
  const gl = new GLTFLoader(); gl.setMeshoptDecoder(MeshoptDecoder);
  // Blender's meshes arrive quantized (16-bit fractions plus a node scale); expand to floats, then bake the node transform in
  const fromB64 = (t) => { const b = atob(t), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; };
  const mesh = (url) => import(url).then((mod) => gl.parseAsync(fromB64(mod.default), '')).then((g) => { let m = null; g.scene.traverse((o) => { if (o.isMesh && !m) m = o; }); m.updateWorldMatrix(true, false);
    const geo = m.geometry;
    for (const k of Object.keys(geo.attributes)) { const at = geo.attributes[k]; if (at.array instanceof Float32Array && !at.normalized) continue;
      const f = new Float32Array(at.count * at.itemSize); for (let i = 0; i < at.count; i++) for (let c = 0; c < at.itemSize; c++) f[i * at.itemSize + c] = c === 0 ? at.getX(i) : c === 1 ? at.getY(i) : c === 2 ? at.getZ(i) : at.getW(i);
      geo.setAttribute(k, new THREE.BufferAttribute(f, at.itemSize)); }
    geo.deleteAttribute('normal'); geo.applyMatrix4(m.matrixWorld); geo.computeVertexNormals(); geo.computeBoundingSphere(); return geo; });
  const [meta, tSkyA, tSkyB, tCol, tLA, tLB, gTerrain, gSummit] = await Promise.all([fetch('assets/world.json').then((r) => r.json()),
    ld('assets/sky_dawn.webp', false, false), ld('assets/sky_dusk.webp', false, false), ld('assets/terrain_color.webp', true), ld('assets/terrain_light_dawn.webp', false), ld('assets/terrain_light_dusk.webp', false),
    mesh(SMALL ? './terrain_low-mesh.js' : './terrain-mesh.js'), mesh('./summit-mesh.js')]);
  const B = meta.bake, cal = B.calibration, K = Math.pow(2, B.meter.ev);         // K: Blender's metered exposure, applied to every light value
  const SIZE = meta.size;
  { const a = THREE.MathUtils.degToRad(cal.sun_az), e = THREE.MathUtils.degToRad(cal.sun_el); U.uSun.value.set(Math.sin(a) * Math.cos(e), Math.sin(e), -Math.cos(a) * Math.cos(e)); }
  const SUN = U.uSun.value;
  Object.assign(U, { tSkyA: { value: tSkyA }, tSkyB: { value: tSkyB }, uSkyK: { value: new THREE.Vector2(B.sky.dawn.scale * K, B.sky.dusk.scale * K) }, uPano: { value: new THREE.Vector2(cal.pano.az_at_u0, cal.pano.deg_per_u) } });
  // blue hour is several stops darker than first light; open the exposure part of the way, as a camera would
  const lum = (c) => c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
  const duskGain = clamp(lum(B.sky.dawn.horizon_anti) / Math.max(1e-6, lum(B.sky.dusk.horizon_anti)) * ART.dusk, 1, 400);
  const sunE = cal.E_sun, skyE = cal.E_sky_horizontal;

  // ---------------------------------------------------------------- sky
  const sky = new THREE.Mesh(new THREE.SphereGeometry(600, 64, 32), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, depthTest: false, uniforms: U,
    vertexShader: 'varying vec3 vD; void main(){ vD=position; vec4 p=projectionMatrix*viewMatrix*vec4(position+cameraPosition,1.); gl_Position=p.xyww; }',
    fragmentShader: SKY_GLSL + /* glsl */`
      varying vec3 vD;
      void main(){ vec3 d=normalize(vD); gl_FragColor=vec4(skyBase(vec3(d.x,max(d.y,0.),d.z)),1.); }` }));
  sky.renderOrder = -10; sky.frustumCulled = false; scene.add(sky);

  // ---------------------------------------------------------------- terrain: Blender's mesh, colour and light bakes
  const terrMat = new THREE.ShaderMaterial({ uniforms: { ...U, tCol: { value: tCol }, tLA: { value: tLA }, tLB: { value: tLB }, uLK: { value: new THREE.Vector2(B.light.dawn.scale * K, B.light.dusk.scale * K) },
      uSize: { value: SIZE }, uSunE: { value: new THREE.Vector3(...sunE).multiplyScalar(K) }, uSkyE: { value: new THREE.Vector3(...skyE).multiplyScalar(K / Math.PI) }, uHaze: { value: ART.haze } },
    vertexShader: 'varying vec3 vW; void main(){ vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }',
    fragmentShader: SKY_GLSL + /* glsl */`
      uniform sampler2D tCol,tLA,tLB; uniform vec2 uLK; uniform float uSize,uHaze; uniform vec3 uSunE,uSkyE; varying vec3 vW;
      void main(){
        vec2 uv=vec2(vW.x/uSize+.5,.5-vW.z/uSize);
        vec3 alb=texture2D(tCol,uv).rgb, la=texture2D(tLA,uv).rgb, lb=texture2D(tLB,uv).rgb;
        vec3 col=alb*mix(la*la*uLK.x,lb*lb*uLK.y,uDusk);
        // haze, matched to Blender's volume: density a + b*exp(-(y+10)/h) per unit, scattering albedo (.86,.9,1)
        vec3 Vd=vW-cameraPosition; float L=length(Vd); vec3 vd=Vd/L;
        float a=.0006, b=.0069, h=3.6, y0=cameraPosition.y+10., q=vd.y*L/h;
        float od=(a*L+b*L*exp(-y0/h)*(abs(q)>1e-4?(1.-exp(-q))/q:1.))*uHaze;
        float T=exp(-od);
        float g=.45, c=dot(vd,uSun), hg=(1.-g*g)/(12.566*pow(1.+g*g-2.*g*c,1.5));
        vec3 ins=vec3(.86,.9,1.)*(uSunE*hg*(1.-uDusk)+uSkyE*mix(1.6,.06,uDusk));
        col=col*T+ins*(1.-T);
        gl_FragColor=vec4(col,1.); }` });
  { const m = new THREE.Mesh(gTerrain, terrMat); m.frustumCulled = false; scene.add(m); }

  // ---------------------------------------------------------------- the hero set: a wind-scoured summit (Blender)
  const hero = V(...meta.hero);
  const gHero = new THREE.Group(); gHero.position.copy(hero); gHero.rotation.y = meta.yaw; scene.add(gHero); gHero.updateMatrixWorld(true);
  const snowN = (() => { // tiling normal map of snow grain (periodic value noise, so it repeats without a seam)
    const n = 512, c = document.createElement('canvas'); c.width = c.height = n; const x = c.getContext('2d'), im = x.createImageData(n, n), hg = new Float32Array(n * n);
    const pv = (u, v, f, o) => { const X = u * f, Y = v * f, xi = Math.floor(X), yi = Math.floor(Y), xf = X - xi, yf = Y - yi, a = xf * xf * (3 - 2 * xf), b = yf * yf * (3 - 2 * yf), h = (i, j) => hash(((i % f) + f) % f, ((j % f) + f) % f, o);
      return lerp(lerp(h(xi, yi), h(xi + 1, yi), a), lerp(h(xi, yi + 1), h(xi + 1, yi + 1), a), b); };
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const u = i / n, v = j / n; hg[j * n + i] = pv(u, v, 7, 1) * 0.5 + pv(u, v, 19, 2) * 0.3 + pv(u, v, 53, 3) * 0.2 + pv(u, v, 131, 4) * 0.12; }
    const at = (i, j) => hg[((j + n) % n) * n + ((i + n) % n)];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const dx = (at(i + 1, j) - at(i - 1, j)) * 9, dy = (at(i, j + 1) - at(i, j - 1)) * 9, l = Math.hypot(dx, dy, 1), k = (j * n + i) * 4;
      im.data[k] = (-dx / l * 0.5 + 0.5) * 255; im.data[k + 1] = (-dy / l * 0.5 + 0.5) * 255; im.data[k + 2] = (1 / l * 0.5 + 0.5) * 255; im.data[k + 3] = 255; }
    x.putImageData(im, 0, 0); const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(14, 14); t.anisotropy = 8; return t; })();
  let ledge; const ledgeMat = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.86, 0.88, 0.92), roughness: 0.62, metalness: 0, normalMap: snowN, normalScale: new THREE.Vector2(0.05, 0.05), transparent: true, envMapIntensity: 1.0 });
  ledgeMat.onBeforeCompile = (s) => { // the summit fades into the terrain behind it, and lit grains glint
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vLp;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvLp=position;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vLp;\nfloat lh(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }')
      .replace('#include <dithering_fragment>', `#include <dithering_fragment>
        float lr=length(vLp.xz); vec2 gc=floor(vLp.xz*260.); float gl=step(.9972,lh(gc))*step(.5,lh(gc+floor(vViewPosition.xy*3.)));
        gl_FragColor.rgb+=vec3(1.,.86,.66)*gl*3.2*smoothstep(8.,1.2,lr)*clamp(gl_FragColor.r*1.6-.3,0.,1.);
        gl_FragColor.a*=smoothstep(17.,11.5,lr);`); };
  { if (!gSummit.attributes.normal) gSummit.computeVertexNormals(); ledge = new THREE.Mesh(gSummit, ledgeMat); ledge.receiveShadow = true; ledge.renderOrder = 1; gHero.add(ledge); }

  // lights: the low sun is the key, the sky and the snow do the fill (image-based, captured from this very place)
  const sunMax = Math.max(...sunE), SUN_I = sunMax * K;
  const sun = new THREE.DirectionalLight(new THREE.Color().setRGB(sunE[0] / sunMax, sunE[1] / sunMax, sunE[2] / sunMax), SUN_I); sun.castShadow = true; sun.shadow.mapSize.set(SMALL ? 1024 : 2048, SMALL ? 1024 : 2048);
  { const c = sun.shadow.camera; c.left = -6.5; c.right = 6.5; c.top = 6.5; c.bottom = -6.5; c.near = 1; c.far = 60; sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.02; sun.shadow.radius = 5; }
  sun.position.copy(hero).addScaledVector(SUN, 30); sun.target.position.copy(hero); scene.add(sun, sun.target);
  const fill = new THREE.HemisphereLight(0x9fb4e6, 0x2a3346, 0); scene.add(fill);       // only lifts the blue-hour shadows a touch

  const goggle = new THREE.Group(); gHero.add(goggle);

  // ---------------------------------------------------------------- spindrift: wind-blown snow around the summit
  const SN = SMALL ? 900 : 2600;
  const seeds = new Float32Array(SN * 4); for (let i = 0; i < seeds.length; i++) seeds[i] = Math.random();
  const sg = new THREE.BufferGeometry(); sg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(SN * 3), 3)); sg.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 4));
  const snowMat = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.NormalBlending,
    uniforms: { ...U, uTime: { value: 0 }, uPx: { value: 30 }, uCentre: { value: V() }, uAlpha: { value: 1 } },
    vertexShader: /* glsl */`uniform float uTime,uPx; uniform vec3 uCentre,uSun; attribute vec4 aSeed; varying float vA; varying float vG;
      void main(){ vec3 p=aSeed.xyz; p.x=fract(p.x+uTime*(.05+.07*aSeed.w)); p.y=fract(p.y*p.y-uTime*(.006+.012*aSeed.w)+sin(uTime*.5+aSeed.w*30.)*.012); p.z=fract(p.z+uTime*.012);
        vec3 pos=uCentre+(p-.5)*vec3(26.,7.,26.)+vec3(0.,2.6,0.); vec4 mv=viewMatrix*vec4(pos,1.); gl_Position=projectionMatrix*mv; float d=max(-mv.z,.05);
        vA=smoothstep(.4,2.,d)*(1.-smoothstep(11.,16.,d))*(.22+.6*aSeed.w); gl_PointSize=vA>.001?min(uPx*(.35+aSeed.w)/d,24.):0.;   // capped: a flake at the lens must not become a screen-sized sprite
        vG=pow(max(dot(normalize(pos-cameraPosition),uSun),0.),3.); }`,
    fragmentShader: /* glsl */`uniform float uAlpha,uDusk; varying float vA; varying float vG; void main(){ float r=length(gl_PointCoord-.5);
      vec3 c=mix(vec3(.80,.86,1.),vec3(1.9,1.25,.75),vG*(1.-uDusk)); gl_FragColor=vec4(c,smoothstep(.5,.05,r)*vA*uAlpha*(.55+vG)); }` });
  const snow = new THREE.Points(sg, snowMat); snow.frustumCulled = false; snow.renderOrder = 6; scene.add(snow);

  // ---------------------------------------------------------------- the mountain's data: trails, lifts, nine riders on one radio channel
  const gData = new THREE.Group(); scene.add(gData);
  const lineMats = [];
  const segs = (flat, lift) => { const out = []; for (let i = 0; i < flat.length - 3; i += 3) out.push(flat[i], flat[i + 1] + lift, flat[i + 2], flat[i + 3], flat[i + 4] + lift, flat[i + 5]); return out; };
  function fatLines(pos, color, width, opacity) { const g = new LineSegmentsGeometry(); g.setPositions(pos); const m = new LineMaterial({ color, linewidth: width, transparent: true, opacity, depthWrite: false, toneMapped: false }); m.userData.o = opacity; lineMats.push(m);
    const l = new LineSegments2(g, m); l.frustumCulled = false; l.renderOrder = 3; gData.add(l); return l; }
  { const tp = [], lp = []; for (const t of meta.trails) { const q = segs(t.p, 0); for (let i = 0; i < q.length; i++) tp.push(q[i]); }
    for (const l of meta.lifts) lp.push(...l.p);
    fatLines(tp, 0x0d1a3a, SMALL ? 2.6 : 3.2, 0.42); fatLines(tp, 0xe4f1ff, SMALL ? 1.1 : 1.3, 0.9); fatLines(lp, 0xf4f7ff, SMALL ? 3.2 : 4, 0.55); fatLines(lp, 0x1b2233, SMALL ? 1.6 : 2, 1); }
  // the line: one long run from the data, drawn in ember
  const runPts = (meta.trails.find((t) => t.n === ART.run) || { p: meta.route }).p;
  fatLines(segs(runPts, 0.03), 0x1a0d08, SMALL ? 4 : 5.4, 0.45); const route = fatLines(segs(runPts, 0.04), 0xffffff, SMALL ? 2.2 : 3, 1);
  // the same line as a path to ride: top to bottom, with distance along it
  const ride = (() => { const P = []; for (let i = 0; i < runPts.length; i += 3) P.push(V(runPts[i], runPts[i + 1], runPts[i + 2]));
    if (P[0].y < P[P.length - 1].y) P.reverse(); const D = [0]; for (let i = 1; i < P.length; i++) D.push(D[i - 1] + P[i].distanceTo(P[i - 1]));
    const at = (d, out) => { d = clamp(d, 0, D[D.length - 1]); let i = 1; while (i < D.length - 1 && D[i] < d) i++; const t = (d - D[i - 1]) / Math.max(1e-6, D[i] - D[i - 1]); return out.copy(P[i - 1]).lerp(P[i], t); };
    return { at, L: D[D.length - 1] }; })();
  const rideP = V(), rideA = V(), rideB = V();
  // nine riders, each owning a 200 ms slot in a 2 s frame
  const riders = [];
  const dot = (() => { const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d'), g = x.createRadialGradient(32, 32, 0, 32, 32, 32); g.addColorStop(0, 'rgba(255,90,31,1)'); g.addColorStop(0.42, 'rgba(255,90,31,1)'); g.addColorStop(0.5, 'rgba(255,255,255,1)'); g.addColorStop(0.72, 'rgba(255,255,255,1)'); g.addColorStop(0.8, 'rgba(16,12,12,.55)'); g.addColorStop(1, 'rgba(16,12,12,0)'); x.fillStyle = g; x.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c); })();
  const glowTex = (() => { const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d'), g = x.createRadialGradient(32, 32, 0, 32, 32, 32); g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.2, 'rgba(255,255,255,.85)'); g.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = g; x.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c); })();
  const nodeTex = (() => { const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d'); x.fillStyle = 'rgba(10,12,18,.75)'; x.beginPath(); x.arc(32, 32, 30, 0, 7); x.fill(); x.fillStyle = '#fff'; x.beginPath(); x.arc(32, 32, 21, 0, 7); x.fill(); return new THREE.CanvasTexture(c); })();
  const ringTex = (() => { const c = document.createElement('canvas'); c.width = c.height = 256; const x = c.getContext('2d'); x.fillStyle = 'rgba(255,255,255,.10)'; x.beginPath(); x.arc(128, 128, 118, 0, 7); x.fill(); x.strokeStyle = 'rgba(20,10,6,.5)'; x.lineWidth = 16; x.beginPath(); x.arc(128, 128, 116, 0, 7); x.stroke(); x.strokeStyle = '#fff'; x.lineWidth = 9; x.beginPath(); x.arc(128, 128, 116, 0, 7); x.stroke(); return new THREE.CanvasTexture(c); })();
  for (let k = 0; k < meta.riders.length; k++) { const [x, y, z] = meta.riders[k];
    const d = new THREE.Sprite(new THREE.SpriteMaterial({ map: dot, color: 0xffffff, transparent: true, depthTest: false, toneMapped: false, sizeAttenuation: false })); d.position.set(x, y, z); d.renderOrder = 5; gData.add(d);
    const ring = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: ringTex, color: 0xff5a1f, transparent: true, depthWrite: false, depthTest: false, toneMapped: false, opacity: 0 })); ring.rotation.x = -Math.PI / 2; ring.position.set(x, y - 0.13, z); ring.renderOrder = 4; gData.add(ring);
    riders.push({ d, ring }); }

  // the trail-picker study run live on one rider: nearest-trail lookup against the selector the study settled on
  const pick = (() => {
    const S = [];   // every trail segment in plan view: trail index, x0, z0, x1, z1
    meta.trails.forEach((t, k) => { const p = t.p; for (let i = 0; i + 5 < p.length; i += 3) S.push(k, p[i], p[i + 2], p[i + 3], p[i + 5]); });
    const near = (x, z, out) => { let bd = 1e9; for (let i = 0; i < S.length; i += 5) { const ax = S[i + 1], az = S[i + 2], dx = S[i + 3] - ax, dz = S[i + 4] - az, L = dx * dx + dz * dz || 1e-9, t = clamp(((x - ax) * dx + (z - az) * dz) / L), px = ax + t * dx - x, pz = az + t * dz - z, d = px * px + pz * pz;
      if (d < bd) { bd = d; out.k = S[i]; out.dx = dx; out.dz = dz; } } return out; };
    const gauss = () => { let u = 0; while (!u) u = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(6.2832 * Math.random()); };
    const runK = Math.max(0, meta.trails.findIndex((t) => t.n === ART.run)), names = meta.trails.map((t) => t.n);
    const NOISE = 5 / meta.unit, SPEED = 10 / meta.unit, FIX = 0.1;       // 5 m of GPS noise; a rider at 10 m/s; 1 Hz fixes played 10 times faster
    const LOOP = (ride.L / SPEED) * FIX + 1.5;                             // seconds of animation per descent, plus a pause at the bottom
    const hit = { k: 0, dx: 0, dz: 0 }, pos = V(), ahead = V(), s = { raw: runK, sel: runK, cand: -1, n: 0, fixAt: -1, lap: -1 };
    const marker = new THREE.Sprite(new THREE.SpriteMaterial({ map: dot, transparent: true, depthTest: false, toneMapped: false, sizeAttenuation: false })); marker.renderOrder = 6; marker.scale.setScalar(0.024); gData.add(marker);
    function update(time) {
      const tl = time % LOOP, lap = Math.floor(time / LOOP), d = Math.min(ride.L, (tl / FIX) * SPEED);
      if (lap !== s.lap) { s.lap = lap; s.raw = s.sel = runK; s.cand = -1; s.n = 0; s.fixAt = -1; }
      ride.at(d, pos); ride.at(d + 0.05, ahead); marker.position.copy(pos); marker.position.y += 0.02;
      const fix = Math.floor(tl / FIX);
      if (fix !== s.fixAt && d < ride.L) { s.fixAt = fix;
        near(pos.x + gauss() * NOISE, pos.z + gauss() * NOISE, hit); s.raw = hit.k;
        // selector: a new trail must be nearest for 4 fixes in a row and run within about 45 degrees of the direction of travel
        const mx = ahead.x - pos.x, mz = ahead.z - pos.z, al = Math.abs(mx * hit.dx + mz * hit.dz) / (Math.hypot(mx, mz) * Math.hypot(hit.dx, hit.dz) + 1e-9);
        if (hit.k === s.sel) { s.cand = -1; s.n = 0; } else if (al > 0.7) { if (hit.k === s.cand) s.n++; else { s.cand = hit.k; s.n = 1; } if (s.n >= 4) { s.sel = s.cand; s.cand = -1; s.n = 0; } } }
      return { pos, raw: names[s.raw], sel: names[s.sel] };
    }
    return { update };
  })();

  // ---------------------------------------------------------------- particle shapes for the last stop (spindrift taking a form)
  const gCloud = new THREE.Group(); gCloud.position.set(0, 3.6, 0); gHero.add(gCloud);
  const PN = SMALL ? 7000 : 18000, shapes = {};
  const pGeo = new THREE.BufferGeometry();
  const aA = new Float32Array(PN * 3), aB = new Float32Array(PN * 3), aR = new Float32Array(PN * 2), aS = new Float32Array(PN);
  for (let i = 0; i < PN; i++) { aR[i * 2] = Math.random(); aR[i * 2 + 1] = Math.random(); }
  pGeo.setAttribute('position', new THREE.BufferAttribute(aA, 3)); pGeo.setAttribute('aTo', new THREE.BufferAttribute(aB, 3)); pGeo.setAttribute('aRnd', new THREE.BufferAttribute(aR, 2)); pGeo.setAttribute('aSpin', new THREE.BufferAttribute(aS, 1));
  const pMat = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uMix: { value: 1 }, uTime: { value: 0 }, uSpin: { value: 0 }, uPx: { value: 20 }, uA: { value: new THREE.Color('#cfe6ff') }, uB: { value: new THREE.Color('#ff5a1f') }, uAlpha: { value: 0 } },
    vertexShader: /* glsl */`uniform float uMix,uTime,uPx,uSpin; attribute vec3 aTo; attribute vec2 aRnd; attribute float aSpin; varying float vE; varying float vS;
      void main(){ float t=clamp(uMix*1.7-aRnd.x*.7,0.,1.); t=t*t*(3.-2.*t); vec3 to=aTo;
        if(aSpin>.5){ vec2 q=to.xy-vec2(0.,.4); float c=cos(uSpin),s=sin(uSpin); to.xy=vec2(0.,.4)+vec2(c*q.x-s*q.y,s*q.x+c*q.y); }   // turbine blades turn about the hub
        vec3 p=mix(position,to,t); float e=sin(t*3.14159);
        vec3 q=p*1.7+uTime*.25; vec3 sw=vec3(sin(q.y*2.1+aRnd.y*6.)+cos(q.z*1.7),sin(q.z*2.3)+cos(q.x*1.9+aRnd.x*6.),sin(q.x*2.)+cos(q.y*1.6));
        p+=sw*(.34*e+.014)+vec3(e*.9,0.,0.); vec4 mv=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*mv; gl_PointSize=min(uPx*(.45+aRnd.y*.9)*(1.+e*1.4)/max(-mv.z,.1),20.); vE=e; vS=aRnd.y; }`,
    fragmentShader: /* glsl */`uniform vec3 uA,uB; uniform float uAlpha; varying float vE; varying float vS; void main(){ float r=length(gl_PointCoord-.5); float a=smoothstep(.5,.0,r); gl_FragColor=vec4(mix(uA,uB,clamp(vE*1.2+step(.93,vS)*.8,0.,1.)),a*(.7+vE*.3)*uAlpha); }` });
  const cloud = new THREE.Points(pGeo, pMat); cloud.frustumCulled = false; cloud.renderOrder = 7; gCloud.add(cloud);
  const fillPts = (fn) => { const a = new Float32Array(PN * 3), v = V(); for (let i = 0; i < PN; i++) { fn(v, i); a[i * 3] = v.x; a[i * 3 + 1] = v.y; a[i * 3 + 2] = v.z; } return a; };
  const jit = (s) => (Math.random() - 0.5) * s;
  const turbineSpin = new Float32Array(PN);
  shapes.turbine = fillPts((v, i) => { const r = Math.random(); turbineSpin[i] = r >= 0.27 ? 1 : 0;
    if (r < 0.2) v.set(jit(0.05) * (1.4 - Math.random()), -1.45 + Math.random() * 1.85, jit(0.05));
    else if (r < 0.27) v.set(jit(0.16), 0.4 + jit(0.14), 0.05 + Math.random() * 0.25);
    else { const k = Math.floor(Math.random() * 3), a = Math.PI / 2 + k * Math.PI * 2 / 3 + 0.35, t = Math.pow(Math.random(), 0.8), w = (1 - t) * 0.09 + 0.012; v.set(Math.cos(a) * t * 1.15 + jit(w) * Math.sin(a), 0.4 + Math.sin(a) * t * 1.15 - jit(w) * Math.cos(a), 0.3 + jit(0.03)); } });
  shapes.chip = fillPts((v) => { const r = Math.random();
    if (r < 0.34) { const s = Math.floor(Math.random() * 4), t = jit(1.5); if (s < 2) v.set(t, s ? 0.75 : -0.75, jit(0.05)); else v.set(s === 2 ? 0.75 : -0.75, t, jit(0.05)); }
    else if (r < 0.7) { const s = Math.floor(Math.random() * 4), k = (Math.floor(Math.random() * 9) - 4) * 0.16, t = 0.75 + Math.random() * 0.34; if (s < 2) v.set(k, s ? t : -t, jit(0.03)); else v.set(s === 2 ? t : -t, k, jit(0.03)); }
    else v.set((Math.floor(Math.random() * 7) - 3) * 0.17 + jit(0.05), (Math.floor(Math.random() * 7) - 3) * 0.17 + jit(0.05), 0.08 + jit(0.04)); });
  try { await document.fonts.load('650 230px Archivo'); } catch (e) { /* falls back to a system face */ }
  shapes.mg = (() => { const c = document.createElement('canvas'); c.width = 420; c.height = 220; const x = c.getContext('2d'); x.fillStyle = '#fff'; x.font = '650 230px Archivo, "Arial Narrow", sans-serif'; if ('fontStretch' in x) x.fontStretch = 'condensed'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText('MG', 210, 118);
    const d = x.getImageData(0, 0, 420, 220).data, pts = []; for (let j = 0; j < 220; j += 2) for (let i = 0; i < 420; i += 2) if (d[(j * 420 + i) * 4 + 3] > 120) pts.push(i, j);
    return fillPts((v) => { const k = Math.floor(Math.random() * (pts.length / 2)) * 2; v.set((pts[k] - 210) / 420 * 3.0 + jit(0.014), -(pts[k + 1] - 110) / 420 * 3.0 + jit(0.014), jit(0.16)); }); })();
  // contact: a radio ping, three rings spreading from one point, like the riders' slots on the research stop
  shapes.ping = fillPts((v) => { const r = Math.random();
    if (r < 0.08) { const a = Math.random() * 6.2832, d = Math.sqrt(Math.random()) * 0.12; v.set(Math.cos(a) * d, Math.sin(a) * d, jit(0.04)); return; }
    const k = r < 0.25 ? 0.42 : r < 0.55 ? 0.84 : 1.26, a = Math.random() * 6.2832; v.set(Math.cos(a) * k + jit(0.03), Math.sin(a) * k + jit(0.03), jit(0.05)); });
  shapes.goggle = shapes.mg;                       // replaced by the goggle itself once the model has loaded
  aA.set(shapes.mg); aB.set(shapes.mg);
  let shapeNow = 'goggle', mixT = 1, spinA = 0;
  function morph(name) { if (!shapes[name] || name === shapeNow) return;
    const t = smooth(mixT), c = Math.cos(spinA), s = Math.sin(spinA);
    for (let i = 0; i < PN; i++) { let bx = aB[i * 3], by = aB[i * 3 + 1]; if (aS[i]) { const qx = bx, qy = by - 0.4; bx = c * qx - s * qy; by = 0.4 + s * qx + c * qy; }
      aA[i * 3] = lerp(aA[i * 3], bx, t); aA[i * 3 + 1] = lerp(aA[i * 3 + 1], by, t); aA[i * 3 + 2] = lerp(aA[i * 3 + 2], aB[i * 3 + 2], t); }
    aB.set(shapes[name]); if (name === 'turbine') aS.set(turbineSpin); else aS.fill(0);
    pGeo.attributes.position.needsUpdate = true; pGeo.attributes.aTo.needsUpdate = true; pGeo.attributes.aSpin.needsUpdate = true; shapeNow = name; mixT = 0; }
  addEventListener('shape', (e) => morph(e.detail));

  // ---------------------------------------------------------------- the phone, standing in the snow beside the goggle
  const phone = new THREE.Group(); phone.position.set(1.55, 0.36, 0.55); phone.rotation.set(-0.2, -0.5, 0.05); phone.visible = false; gHero.add(phone);
  const tex = (url) => { const t = tl.load(url); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; };
  const phoneScreens = ['home', 'maps', 'line-lab', 'run', 'crew'].map((n) => tex('app/' + n + '.webp'));
  const screenMat = new THREE.MeshBasicMaterial({ map: phoneScreens[0], toneMapped: false });
  { const body = new THREE.Mesh(new RoundedBoxGeometry(0.47, 0.98, 0.05, 4, 0.045), new THREE.MeshPhysicalMaterial({ color: 0x14161a, roughness: 0.35, metalness: 0.7, clearcoat: 0.6 })); body.castShadow = true; phone.add(body);
    const scr = new THREE.Mesh(new THREE.PlaneGeometry(0.43, 0.93), screenMat); scr.position.z = 0.0262; phone.add(scr);
    const glass = new THREE.Mesh(new THREE.PlaneGeometry(0.445, 0.955), new THREE.MeshPhysicalMaterial({ color: 0x000000, roughness: 0.05, metalness: 0, transparent: true, opacity: 0.16, clearcoat: 1 })); glass.position.z = 0.0268; phone.add(glass); }
  // the Bluetooth link: dots travelling from the phone to the strap pod
  const linkPts = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ map: glowTex, color: 0x9fd0ff, size: 0.09, transparent: true, depthWrite: false, toneMapped: false, blending: THREE.AdditiveBlending })); linkPts.frustumCulled = false; linkPts.visible = false; gHero.add(linkPts);
  linkPts.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(26 * 3), 3));

  // ---------------------------------------------------------------- goggle model
  const parts = {}, base = {}; let ready = false, bornAt = 0, modelR = 1, restY = 0.5; const S = ART.S;
  const podC = V(), cG = V(0, 0.5, 0), signal = { lines: null, mat: null, nodes: [] };
    const b64 = (s) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; };
  const loader = new GLTFLoader(); loader.setMeshoptDecoder(MeshoptDecoder);
  await new Promise((res, rej) => loader.parse(b64(GLB_B64), '', (gltf) => {
    const model = gltf.scene; model.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(model), c = box.getCenter(V());
    const holder = new THREE.Group(); holder.scale.setScalar(S); holder.position.copy(c).multiplyScalar(-S); holder.add(model); goggle.add(holder);
    modelR = box.getSize(V()).length() * 0.5 * S; restY = (c.y - box.min.y) * S - 0.03; cG.set(0, restY, 0);
    let idx = 0; const areaList = [], podBox = new THREE.Box3();
    model.traverse((o) => { if (!o.isMesh) return; o.material = o.material.clone(); o.castShadow = true; o.receiveShadow = true; parts[o.name] = o; o.material.envMapIntensity = 1.0;
            const bb = new THREE.Box3().setFromObject(o), pc = bb.getCenter(V()).sub(c), ex = o.userData && o.userData.explode, grp = o.parent ? o.parent.name : '';
      // exploded view: pod parts follow the model's own explode data, the rest separate front to back like a product drawing
      const all = V(pc.x * 0.55, pc.y * 0.8, pc.z * 0.9);
      if (grp === 'Lens') all.z += o.name === 'LensOuter' ? 0.135 : 0.1; else if (grp === 'Frame') all.z += 0.045; else if (grp === 'padding') all.z -= 0.04; else if (grp === 'Strap') all.z -= 0.05;
      else if (grp === 'OpticalModule') { all.z += 0.02; all.y += 0.075; } else if (grp === 'Antennas') { all.y += 0.05; all.x += Math.sign(pc.x) * (Math.abs(pc.x) > 0.05 ? 0.05 : 0); }
      else if (grp.indexOf('Temple') === 0) all.x += Math.sign(pc.x) * 0.035;
      base[o.name] = { pos: o.position.clone(), dir: ex ? V(ex.dir[0], ex.dir[1], ex.dir[2]).normalize() : pc.clone().add(V(0, 0.01, 0)).normalize(), mm: ex ? ex.mm * 0.001 : 0, all, order: idx++, pod: !!ex, pc };
      if (ex) podBox.union(bb); areaList.push(o); });
    if (parts.LensOuter) parts.LensOuter.material.envMapIntensity = 1.15;
    podBox.getCenter(podC).sub(c).multiplyScalar(S).add(V(0, restY, 0));
    // signal paths: every sensor into one state object on the board, then out to the optical engine
    { const P = (n) => parts[n] ? new THREE.Box3().setFromObject(parts[n]).getCenter(V()).sub(c).multiplyScalar(S).add(V(0, restY, 0)) : null;
      const hub = P('SystemOnModule'), eng = P('OpticalEngine'), seg = [];
      const arc = (a, b, lift) => { const m = a.clone().lerp(b, 0.5); m.y += lift; const cv = new THREE.QuadraticBezierCurve3(a, m, b), pts = cv.getPoints(22); for (let i = 0; i < pts.length - 1; i++) seg.push(pts[i].x, pts[i].y, pts[i].z, pts[i + 1].x, pts[i + 1].y, pts[i + 1].z); };
      ['GnssPatch', 'LoraElementA', 'LoraElementB', 'Imu', 'BtModule', 'DPadRocker'].forEach((n, i) => { const p = P(n); if (p && hub) arc(p, hub, 0.22 + (i % 3) * 0.1); });
      if (hub && eng) arc(hub, eng, 0.55);
      const g = new LineSegmentsGeometry(); g.setPositions(seg); const m = new LineMaterial({ color: 0xcfe6ff, linewidth: 1.6, transparent: true, opacity: 0, depthTest: false, dashed: true, dashSize: 0.06, gapSize: 0.045, toneMapped: false });
      const l = new LineSegments2(g, m); l.computeLineDistances(); l.renderOrder = 9; l.frustumCulled = false; l.visible = false; goggle.add(l); signal.lines = l; signal.mat = m;
      for (const n of ['GnssPatch', 'LoraElementA', 'LoraElementB', 'Imu', 'BtModule', 'DPadRocker', 'SystemOnModule', 'OpticalEngine']) { const p = P(n); if (!p) continue; const key = n === 'SystemOnModule' || n === 'OpticalEngine';
        const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: nodeTex, color: key ? 0xff5a1f : 0xdcefff, transparent: true, depthTest: false, toneMapped: false, opacity: 0 })); s.position.copy(p); s.scale.setScalar(key ? 0.075 : 0.05); s.renderOrder = 10; goggle.add(s); signal.nodes.push(s); } }
    // particle shape: the goggle itself
    { // the frame, lens and temples only: the strap, padding and pod made the outline read as a bottle
      const grpOf = (m) => (m.parent ? m.parent.name : ''), keep = (m) => { const g = grpOf(m); return g === 'Frame' || g === 'Lens' || g.indexOf('Temple') === 0; };
      const outline = areaList.filter(keep).length > 3 ? areaList.filter(keep) : areaList;
      const samplers = outline.map((m) => { const s = new MeshSurfaceSampler(m).build(), z = new THREE.Box3().setFromObject(m).getSize(V()); return { s, m, a: (z.x * z.y + z.y * z.z + z.x * z.z + 1e-6) * (grpOf(m) === 'Frame' ? 1.8 : 1) }; });
      const tot = samplers.reduce((t, x) => t + x.a, 0); let acc = 0; const cum = samplers.map((x) => (acc += x.a / tot));
      shapes.goggle = fillPts((v) => { const r = Math.random(); let k = 0; while (k < cum.length - 1 && cum[k] < r) k++; samplers[k].s.sample(v); v.applyMatrix4(samplers[k].m.matrixWorld).sub(c).multiplyScalar(S * 2.3); });
      if (shapeNow === 'goggle') { aA.set(shapes.goggle); aB.set(shapes.goggle); pGeo.attributes.position.needsUpdate = true; pGeo.attributes.aTo.needsUpdate = true; } }
    res(); }, rej));

  // image-based light captured from the summit itself, so the lens mirrors the range
  const pmrem = new THREE.PMREMGenerator(renderer);
  const cubeRT = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType }); const cubeCam = new THREE.CubeCamera(0.3, 700, cubeRT); cubeCam.position.copy(hero).add(V(0, restY, 0));
  const envs = [null, null];
  function captureEnv() { const hid = [goggle, snow, gData, gCloud, phone, linkPts].map((o) => [o, o.visible]); hid.forEach(([o]) => { o.visible = false; });
    for (let k = 0; k < 2; k++) { U.uDusk.value = k; cubeCam.update(renderer, scene); if (envs[k]) envs[k].dispose(); envs[k] = pmrem.fromCubemap(cubeRT.texture).texture; }
    U.uDusk.value = 0; scene.environment = envs[0]; hid.forEach(([o, v]) => { o.visible = v; }); }

  // ---------------------------------------------------------------- post: lens aperture and HUD light, whiteout, grade, grain
  const hudCanvas = document.createElement('canvas'); hudCanvas.width = 1440; hudCanvas.height = 300; const hudCtx = hudCanvas.getContext('2d'); hudCtx.fillStyle = '#000'; hudCtx.fillRect(0, 0, 1440, 300);
  const hudTex = new THREE.CanvasTexture(hudCanvas); hudTex.colorSpace = THREE.SRGBColorSpace;
  const hudFrames = ['stopped', 'moving', 'map', 'friend-sos'].map((n) => { const im = new Image(); im.src = 'hud/' + n + '.png'; return im; }); let hudShown = -1;
  const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: SMALL || (devicePixelRatio || 1) > 1.4 ? 0 : 4 }));
  composer.addPass(new RenderPass(scene, camera));
  const fx = new ShaderPass({
    uniforms: { tDiffuse: { value: null }, tHud: { value: hudTex }, uWhite: { value: 0 }, uCA: { value: 0.001 }, uTime: { value: 0 }, uRes: { value: new THREE.Vector2(1, 1) },
      uLens: { value: 0 }, uZone: { value: new THREE.Vector4(0.7, 0.5, 0.25, 0.3) }, uHud: { value: 0 }, uDusk: { value: 0 }, uExpo: { value: 1 }, uScrim: { value: new THREE.Vector2(1, 0) } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',
    fragmentShader: NOISE_GLSL + /* glsl */`uniform sampler2D tDiffuse,tHud; uniform float uWhite,uCA,uTime,uLens,uHud,uDusk,uExpo; uniform vec2 uRes,uScrim; uniform vec4 uZone; varying vec2 vUv;
      void main(){ vec2 uv=vUv,c=uv-.5; float asp=uRes.x/uRes.y; vec2 q=uv*vec2(asp,1.);
        // spindrift whiteout between shots: streaks driven across the frame by the wind
        float lvl=uWhite*1.7; float streak=fb(q*vec2(1.6,7.)+vec2(-uTime*1.4,uTime*.1)), body=fb(q*3.+vec2(-uTime*.5,2.));
        float m=smoothstep(1.25-lvl,1.5-lvl,streak*.6+body*.5+uWhite*.25);
        vec2 disp=vec2(streak-.5,0.)*.03*m;
        vec2 d=c*uCA*(1.+m*4.);
        vec3 col=vec3(texture2D(tDiffuse,uv+disp+d).r,texture2D(tDiffuse,uv+disp).g,texture2D(tDiffuse,uv+disp-d).b);
        // inside the goggle: a lens-shaped aperture in dark foam, tinted like the lens, with the display's light added on top
        if(uLens>.001){ vec2 p=(uv-uZone.xy)/uZone.zw; p.x*=1.; float se=pow(abs(p.x),3.2)+pow(abs(p.y),3.2);
          float nose=1.-smoothstep(.34,.42,length((p-vec2(0.,-1.12))*vec2(1.,.9)));
          float open=(1.-smoothstep(.93,1.,se))*(1.-nose);
          vec3 tint=col*vec3(.98,.80,.66)*.78;
          vec2 hp=(uv-vec2(uZone.x,uZone.y+uZone.w*.34))/vec2(uZone.z*.98,uZone.z*.98*asp*(400./1920.)); vec3 hud=vec3(0.);
          if(abs(hp.x)<1.&&abs(hp.y)<1.) hud=texture2D(tHud,hp*.5+.5).rgb;
          tint+=hud*(hud+.25)*uHud*3.4;
          float rim=smoothstep(.80,.97,se)*(1.-smoothstep(.97,1.02,se));
          float gl=dot(col,vec3(.3,.5,.2)); vec3 foam=mix(vec3(gl),col,.5)*vec3(.20,.17,.16)+vec3(.006)+vec3(.07,.05,.04)*rim*.6;
          col=mix(col,mix(foam,tint,open),uLens); }
        col=mix(col,mix(vec3(.92,.96,1.08),vec3(.30,.34,.50),uDusk)*(.62+.55*streak+.25*body)/uExpo,m*.95);
        // legibility scrim under the lettering, then grade, vignette and grain
        float sc=uScrim.x>.5?smoothstep(.60,.04,uv.x):smoothstep(.60,.08,uv.y); col*=1.-sc*uScrim.y;
        float lum=dot(col,vec3(.2126,.7152,.0722)), le=lum*uExpo; col=mix(col,col*vec3(.86,.97,1.14),smoothstep(.55,.0,le)*.6); col=mix(vec3(lum),col,1.12);
        col*=1.-.42*dot(c,c);
        col+=(h21(uv*uRes+fract(uTime)*91.)-.5)*.024*(.35+le)/uExpo;
        gl_FragColor=vec4(max(col,0.),1.); }`,
  });
  fx.uniforms.tHud.value = hudTex;          // ShaderPass clones its uniforms; the pass must sample the live canvas texture
  composer.addPass(fx); composer.addPass(new OutputPass());

  // ---------------------------------------------------------------- input
  const ptr = { x: 0, y: 0 }, drag = { on: false, id: 0, x: 0, y: 0, yaw: 0, pitch: 0, idle: 9 };
  addEventListener('pointermove', (e) => { ptr.x = (e.clientX / innerWidth) * 2 - 1; ptr.y = (e.clientY / innerHeight) * 2 - 1;
    if (drag.on && e.pointerId === drag.id) { drag.yaw += (e.clientX - drag.x) * 0.008; drag.pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.005, -0.5, 0.5); drag.x = e.clientX; drag.y = e.clientY; drag.idle = 0; } }, { passive: true });
  canvas.addEventListener('pointerdown', (e) => { if (e.button !== 0) return; drag.on = true; drag.id = e.pointerId; drag.x = e.clientX; drag.y = e.clientY; doc.classList.add('dragging'); });
  const endDrag = () => { drag.on = false; doc.classList.remove('dragging'); };
  addEventListener('pointerup', endDrag); addEventListener('pointercancel', endDrag);

  // ---------------------------------------------------------------- layout
  let W = 1, H = 1, PR = 1, prCap = SMALL ? 1.5 : 1.75; const zone = { cx: 0, cy: 0, r: 1, w: 1, h: 1 };
  function measure() {
    W = innerWidth; H = innerHeight; PR = Math.min(devicePixelRatio || 1, prCap);
    renderer.setPixelRatio(PR); renderer.setSize(W, H, false); composer.setPixelRatio(PR); composer.setSize(W, H);
    camera.aspect = W / H; fx.uniforms.uRes.value.set(W, H); fx.uniforms.uScrim.value.x = W >= 900 ? 1 : 0;
    const r = zoneEl.getBoundingClientRect(); zone.cx = r.left + r.width / 2; zone.cy = r.top + r.height / 2; zone.r = Math.min(r.width, r.height) / 2; zone.w = r.width; zone.h = r.height;
    // How far left of the zone centre each stop's model reaches, in zone radii (measured from the projected vertices, which
    // scale with zone.r at every screen size; stop 4 is the trail map, stop 7 the snow shape). Each text panel ends before it.
    { const REACH = [0.81, 1.61, 1.0, 0.92, 1.3, 1.34, 1.37, 0.8]; document.querySelectorAll('.panel').forEach((el, i) => {
      el.style.setProperty('--room', Math.round(zone.cx - ((REACH[i] ?? 1) + 0.07) * zone.r) + 'px'); }); }
    const a = Math.min(r.width / 2, r.height / 2 * 1.75), b = Math.min(r.height / 2, a / 1.45); fx.uniforms.uZone.value.set(zone.cx / W, 1 - zone.cy / H, a / W, b / H);
    snowMat.uniforms.uPx.value = 26 * PR * (H / 900); pMat.uniforms.uPx.value = 24 * PR * (H / 900);
    for (const m of lineMats) m.resolution.set(W, H); if (signal.mat) signal.mat.resolution.set(W, H);
  }
  addEventListener('resize', measure); measure();

  // ---------------------------------------------------------------- the film: Cycles frames scrubbed by the scroll bar
  // Stop i sits on frame n*i; between stops the frames play the camera move. The picture comes from the frames; WebGL draws
  // only what moves or answers the visitor (spindrift, signal paths, the trail data, the last stop's shapes, the display in
  // the lens), through the camera Blender used for the frame on screen. Terrain, summit and goggle stay as depth only, so
  // those overlays still pass behind them.
  const FILM = await (async (cam) => {
    const cv = document.getElementById('film');
    if (!cam || !cam.frames || !cv) return null;
    const n = cam.frames.length, dir = 'frames/' + FILM_SET + '/', imgs = new Array(n).fill(null), cx = cv.getContext('2d');
    const FW = 1920, FH = 1080, tanH = (d) => Math.tan(THREE.MathUtils.degToRad(d) / 2);
    const P = { x: FW / 2 - cam.shift[0] * FH, y: FH / 2 + cam.shift[1] * FH };          // where the optical axis meets the frame (Blender's shift is in frame heights)
    const load = (k) => new Promise((res) => { const im = new Image(); im.decoding = 'async';
      im.onload = () => { imgs[k] = im; res(true); }; im.onerror = () => res(false); im.src = dir + 'f' + String(k).padStart(3, '0') + '.webp'; });
    const order = [], seen = new Set(), add = (k) => { if (k >= 0 && k < n && !seen.has(k)) { seen.add(k); order.push(k); } };
    for (let k = 0; k < n; k += cam.n) add(k);                                            // every stop first, then halve the gaps
    for (let step = cam.n / 2; step >= 1; step = Math.floor(step / 2)) { for (let k = step; k < n; k += step) add(k); if (step === 1) break; }
    const first = await Promise.race([load(0), new Promise((r) => setTimeout(() => r(false), 15000))]);
    if (!first) return null;
    { const q = order.filter((k) => k !== 0); const run = async () => { while (q.length) await load(q.shift()); }; Promise.all([run(), run(), run(), run()]); }
    const hud = cam.hud || { x: 0.44, y: 0.27, w: 0.5 };
    let shown = -1, lay = null;
    addEventListener('resize', () => { lay = null; });
    function layout() {
      const dpr = Math.min(devicePixelRatio || 1, 2); cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      cx.setTransform(dpr, 0, 0, dpr, 0, 0); cx.imageSmoothingEnabled = true; cx.imageSmoothingQuality = 'high';
      // wide screens: the frame fills the screen exactly as rendered. Narrow screens: the frame fills only the band above
      // the text (the page darkens everything below it anyway), so the whole subject fits the zone instead of a close-up
      const band = W < 900 ? Math.min(H, zone.cy + zone.h / 2 + 70) : H;
      const s = Math.max(W / FW, band / FH);
      const ox = clamp(zone.cx - s * P.x, W - s * FW, 0), oy = clamp(zone.cy - s * P.y, band - s * FH, 0);
      lay = { s, ox, oy, px: ox + s * P.x, py: oy + s * P.y, bot: band < H ? oy + s * FH : 0 }; shown = -1;
    }
    const nearest = (k) => { if (imgs[k]) return k; for (let d = 1; d < n; d++) { if (k - d >= 0 && imgs[k - d]) return k - d; if (k + d < n && imgs[k + d]) return k + d; } return 0; };
    return { n, apply(p, lens, time) {
      if (!lay) layout();
      const k = nearest(clamp(Math.round(p * cam.n), 0, n - 1)), fr = cam.frames[k], L = lay, hudOn = lens > 0.01;
      if (k !== shown || hudOn) { shown = k;
        if (L.bot) { cx.fillStyle = '#080b12'; cx.fillRect(0, 0, W, H); }
        cx.drawImage(imgs[k], L.ox, L.oy, L.s * FW, L.s * FH);
        if (L.bot) { const g = cx.createLinearGradient(0, L.bot - 90, 0, L.bot); g.addColorStop(0, 'rgba(8,11,18,0)'); g.addColorStop(1, 'rgba(8,11,18,1)'); cx.fillStyle = g; cx.fillRect(0, L.bot - 90, W, 91); }
        if (hudOn) { const j = Math.floor(time / 3.6) % hudFrames.length, im = hudFrames[j], ph = (time / 3.6) % 1, a = lens * smooth(ph / 0.08) * smooth((1 - ph) / 0.08);
          if (im.complete && im.naturalWidth && a > 0.01) { const w = hud.w * FW * L.s, h = (w * im.naturalHeight) / im.naturalWidth;
            cx.globalAlpha = a; cx.globalCompositeOperation = 'screen'; cx.drawImage(im, L.ox + hud.x * FW * L.s, L.oy + hud.y * FH * L.s, w, h);
            cx.globalAlpha = 1; cx.globalCompositeOperation = 'source-over'; } } }
      camera.position.fromArray(fr.p); camera.quaternion.fromArray(fr.q);
      camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan((tanH(fr.fov) * H) / (FH * L.s)));
      camera.setViewOffset(W, H, W / 2 - L.px, H / 2 - L.py, W, H);
      return k;
    } };
  })(await filmP);
  if (FILM) {
    sky.visible = false; terrMat.colorWrite = false; ledgeMat.colorWrite = false; sun.castShadow = false;
    for (const n in parts) parts[n].material.colorWrite = false;
    phone.traverse((o) => { if (o.material) o.material.colorWrite = false; });
    renderer.setClearColor(0x000000, 0); doc.classList.add('film');
    for (const h of document.querySelectorAll('.hint')) if (/Drag the goggle/.test(h.textContent)) h.textContent = 'Scroll to move through the build.';
  }

  // ---------------------------------------------------------------- callouts: small labels tied to parts, kept inside the zone
  const tagHost = document.getElementById('tags'), capEl = document.getElementById('cap');
  const TAGS = [
    { stop: 1, part: 'DPadRocker', t: 'Five-button rocker' }, { stop: 1, part: 'Pcb', t: '58 × 36 mm board' }, { stop: 1, part: 'PouchCell', t: 'Curved cell' }, { stop: 1, part: 'CrushRibs', t: 'Crush ribs' },
    { stop: 3, part: 'GnssPatch', t: 'GPS' }, { stop: 3, part: 'LoraElementA', t: 'LoRa' }, { stop: 3, part: 'LoraElementB', t: 'LoRa' }, { stop: 3, part: 'Imu', t: 'Inertial sensor, compass' },
    { stop: 3, part: 'BtModule', t: 'Bluetooth' }, { stop: 3, part: 'DPadRocker', t: 'Button pad' }, { stop: 3, part: 'SystemOnModule', t: 'RiderState', key: 1 }, { stop: 3, part: 'OpticalEngine', t: 'Micro-OLED', key: 1 },
  ];
  TAGS.push({ stop: 5, part: 'OpticalEngine', t: 'Display and driver board, $187.28', key: 1 }, { stop: 5, part: 'SystemOnModule', t: 'Raspberry Pi Zero 2W, $53.91' },
    { stop: 5, part: 'GnssPatch', t: 'Cold-rated GPS, $44.95' }, { stop: 5, part: 'LoraElementA', t: 'LoRa radio, $19.74' }, { stop: 5, part: 'Imu', t: 'IMU about $8, compass about $15' }, { stop: 5, part: 'PouchCell', t: 'Battery, about $25' });
  const tagRaw = { stop: 4, t: 'Nearest trail', mob: 1 }, tagSel = { stop: 4, t: 'Selector', key: 1, mob: 1 }; TAGS.push(tagRaw, tagSel);
  const setTag = (t, txt) => { if (t.el && t.txt !== txt) { t.txt = txt; t.el.textContent = txt; t.wd = 0; } };
  if (tagHost) for (const t of TAGS) { const e = document.createElement('span'); e.className = 'tag' + (t.key ? ' key' : ''); e.textContent = t.t; tagHost.appendChild(e); t.el = e; t.c = t.part && parts[t.part] ? (parts[t.part].geometry.computeBoundingBox(), parts[t.part].geometry.boundingBox.getCenter(V())) : null; t.wd = 0; }
  const CAPS = ['Concept model of the goggle on the Loveland ski area in Colorado, built from public elevation data', 'The strap pod, opened along its assembly axis', 'Frames from the goggle firmware, composited over the mountain', 'Every sensor writes one state object; the display reads it',
    'Nine riders share one radio channel, a 200 ms slot each. The marker runs the trail-name test with 5 m of GPS noise, 10 times faster than riding.', 'Every part separated front to back, labelled with what the prototype part costs', 'Maps and routes reach the goggle over Bluetooth', 'Elevation from Mapzen terrain tiles (USGS 3DEP). Trails © OpenStreetMap contributors.'];
  let capI = -1; const tv = V();
  function layoutTags(stopNear, amt) {
    if (capEl) { const i = amt > 0.5 ? stopNear : -1; if (i !== capI) { capI = i; capEl.classList.toggle('on', i >= 0); if (i >= 0) capEl.textContent = CAPS[i]; } }
    if (!tagHost) return; const zr = { l: zone.cx - zone.w / 2, r: zone.cx + zone.w / 2, t: zone.cy - zone.h / 2, b: zone.cy + zone.h / 2 }, placed = [];
    for (const t of TAGS) { const on = t.stop === stopNear && amt > 0.75 && (W >= 900 || t.mob) && (t.w || (t.c && goggle.visible));   // part labels need the wide layout; height does not matter
      if (!on) { if (t.on) { t.el.classList.remove('on'); t.on = false; } continue; }
      if (t.w) tv.copy(t.w); else parts[t.part].localToWorld(tv.copy(t.c)); tv.project(camera);
      let x = (tv.x * 0.5 + 0.5) * W, y = (-tv.y * 0.5 + 0.5) * H; if (!t.wd) t.wd = t.el.offsetWidth || 80;
      const right = x < zone.cx; t.el.classList.toggle('l', !right); let lx = right ? x + 14 : x - 14 - t.wd, ly = y - 7; lx = clamp(lx, zr.l, zr.r - t.wd); ly = clamp(ly, zr.t, zr.b - 16);
      for (let pass = 0; pass < 6; pass++) for (const q of placed) if (Math.abs(q.y - ly) < 17 && lx < q.x + q.w + 8 && q.x < lx + t.wd + 8) ly = q.y + 17;
      placed.push({ x: lx, y: ly, w: t.wd }); t.el.style.transform = `translate(${lx.toFixed(1)}px,${ly.toFixed(1)}px)`; if (!t.on) { t.el.classList.add('on'); t.on = true; } }
  }

  // ---------------------------------------------------------------- the eight shots
  // Orbit shots frame a sphere of radius R around a centre into the zone. 'w' marks world-space shots (the aerial).
  const eye = V(0, restY + 2.3, 0.3), eyeDir = V(0, -0.24, 1).applyAxisAngle(V(0, 1, 0), ART.riderTurn + (meta.yaw_web - meta.yaw));   // same world direction after Blender turned the set
  const SHOTS = [
    { c: cG, R: modelR * 0.88, yaw: 0.0, pitch: 0.09, fov: 30, gy: -0.52 },                                   // 0 first light
    { c: podC.clone().add(V(-0.22, 0, -0.05)), R: modelR * 0.66, yaw: 3.02, pitch: 0.3, fov: 30, gy: 0, pod: 1 },                            // 1 the strap pod, opened
    { pos: eye, look: eye.clone().add(eyeDir), fov: 56, lens: 1, gy: 0 },                               // 2 through the lens
    { c: cG.clone().add(V(-0.1, 0.1, -0.1)), R: modelR * 0.86, yaw: -0.95, pitch: 0.5, fov: 30, gy: 0, sig: 1, pod: 0.55 }, // 3 signal paths
    { w: 1, c: V(...meta.aerial), get R() { return ART.aerial.R; }, get yaw() { return ART.aerial.yaw; }, get pitch() { return ART.aerial.pitch; }, fov: 30, data: 1 }, // 4 nine riders, one channel
    { c: cG.clone().add(V(0, 1.2, 0.12)), R: modelR * 1.38, yaw: 0.72, pitch: 0.2, fov: 30, gy: 0, all: 1, pod: 1, up: 1.2 },   // 5 priced to the part
    { c: V(1.05, restY + 0.05, 0.38), R: modelR * 0.96, yaw: 0.42, pitch: 0.13, fov: 30, gy: -0.25, phone: 1 },                 // 6 the phone
    { c: V(0, 3.6, 0), R: 1.9, yaw: Math.PI, pitch: 0.02, fov: 30, gy: Math.PI + 0.45, dusk: 1, data: 0, cloud: 1 },          // 7 blue hour
  ];
  const CUT = { 3: 1, 4: 1 };                                    // these transitions change set under a whiteout
  const num = (s, k) => s[k] || 0;
  const tmpA = V(), tmpB = V(), posA = V(), posB = V(), lookA = V(), lookB = V(), off = { x: 0, y: 0 };
  function shotPose(s, pos, look, dyaw, dpitch) {
    if (s.pos) { pos.copy(s.pos); look.copy(s.look); // free look inside the goggle
      tmpA.copy(look).sub(pos).applyAxisAngle(V(0, 1, 0), -dyaw * 0.6).add(V(0, -dpitch * 0.5, 0)); look.copy(pos).add(tmpA); }
    else { const tan = Math.tan(THREE.MathUtils.degToRad(s.fov / 2)), d = (s.R * H) / (2 * tan * zone.r), yaw = s.yaw + (s.w ? dyaw : 0), pitch = clamp(s.pitch + (s.w ? dpitch * 0.4 : 0), 0.02, 1.3);
      look.copy(s.c); pos.set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)).multiplyScalar(d).add(s.c); }
    if (!s.w) { gHero.localToWorld(pos); gHero.localToWorld(look); }
  }

  // ---------------------------------------------------------------- loop
  let last = performance.now(), time = 0, pS = scrollY / Math.max(1, innerHeight), lastP = pS, vel = 0, envAt = -1, slow = 0, phoneI = 0;
  const st = { pod: 0, all: 0, sig: 0, lens: 0, data: 0, dusk: 0, phone: 0, cloud: 0, up: 0, gy: 0 };
  function tick(now) {
    requestAnimationFrame(tick);
    if (document.hidden) { last = now; return; }
    const rawDt = (now - last) / 1000, dt = Math.min(0.05, rawDt); last = now; time += dt;
    // adaptive quality: if frames run long, drop multisampling first, then render fewer pixels
    if (rawDt > 0.045) { if (++slow > 40) { slow = 0;
      if (composer.renderTarget1.samples) { for (const rt of [composer.renderTarget1, composer.renderTarget2]) { rt.samples = 0; rt.dispose(); } }
      else if (prCap > 1) { prCap = Math.max(1, prCap - 0.25); measure(); } } } else slow = Math.max(0, slow - 1);
    const dbg = window.__dbg;
    const pT = dbg && dbg.p != null ? dbg.p : clamp(scrollY / Math.max(1, innerHeight), 0, STOPS - 1);
    pS = REDUCED || dbg ? pT : lerp(pS, pT, 1 - Math.exp(-dt * 6));
    vel = lerp(vel, Math.abs(pS - lastP) / Math.max(dt, 0.001), 0.2); lastP = pS;
    if (FILM) { drag.yaw = 0; drag.pitch = 0; }               // the film is fixed: the goggle must sit where Blender rendered it
    if (!drag.on) { drag.idle += dt; if (drag.idle > 1.5) { const r = 1 - Math.exp(-dt * 2); drag.yaw = lerp(drag.yaw, 0, r); drag.pitch = lerp(drag.pitch, 0, r); } }
    const mx = REDUCED ? 0 : ptr.x, my = REDUCED ? 0 : ptr.y;

    const i0 = Math.min(STOPS - 2, Math.floor(pS)), f = pS - i0, A = SHOTS[i0], B = SHOTS[i0 + 1], cut = !!CUT[i0];
    // a held beat at each stop, then the move
    const e = cut ? (f < 0.5 ? 0 : 1) : smooth((f - 0.12) / 0.76);
    const white = cut ? smooth(1 - Math.abs(f - 0.5) / (ART.ride && i0 === 4 && !REDUCED ? 0.09 : 0.34)) : 0;
    for (const k in st) st[k] = lerp(num(A, k), num(B, k), k === 'gy' && !cut ? e : e);
    // inside the goggle the lens aperture closes in early and opens late, so the camera never shows the model's inside
    st.lens = A.lens ? 1 - smooth((f - 0.14) / 0.3) : B.lens ? smooth((f - 0.56) / 0.3) : 0;
    const dyaw = drag.yaw + mx * 0.1, dpitch = drag.pitch + my * 0.06;
    shotPose(A, posA, lookA, dyaw, dpitch); shotPose(B, posB, lookB, dyaw, dpitch);
    if (!cut && !A.pos && !B.pos && !A.w && !B.w) { // orbit to orbit: travel around the subject, not through it
      const tan = Math.tan(THREE.MathUtils.degToRad(lerp(A.fov, B.fov, e) / 2)), R = lerp(A.R, B.R, e), d = (R * H) / (2 * tan * zone.r), yaw = lerp(A.yaw, B.yaw, e), pitch = lerp(A.pitch, B.pitch, e) + Math.sin(e * Math.PI) * 0.1;
      tmpB.copy(A.c).lerp(B.c, e); posA.set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)).multiplyScalar(d).add(tmpB); lookA.copy(tmpB); gHero.localToWorld(posA); gHero.localToWorld(lookA);
      camera.position.copy(posA); tmpA.copy(lookA);
    } else { camera.position.copy(posA).lerp(posB, e); tmpA.copy(lookA).lerp(lookB, e); }
    let fov = lerp(A.fov, B.fov, e), riding = 0;
    if (ART.ride && i0 === 4 && !REDUCED && f < 0.5) {                          // drop onto the line and ride it, a few hundred metres down
      riding = smooth((f - 0.06) / 0.12); const prog = (f - 0.08) / 0.38, d = ride.L * (0.04 + 0.86 * clamp(prog) * (0.6 + 0.4 * clamp(prog)));
      ride.at(d, rideA); ride.at(d + 2.2, rideB); ride.at(d - 2.4, rideP);      // a chase drone: 100 m up, 240 m behind, looking down the line
      rideP.y += 1.05; rideB.y -= 0.25;
      camera.position.lerp(rideP, riding); tmpA.lerp(rideB, riding); fov = lerp(fov, 50, riding);
    }
    if (dbg && dbg.pos) { camera.position.fromArray(dbg.pos); tmpA.fromArray(dbg.look); }
    camera.fov = dbg && dbg.fov ? dbg.fov : fov; camera.lookAt(tmpA);
    if (!REDUCED && !st.lens) { camera.position.x += Math.sin(time * 0.21) * 0.012; camera.position.y += Math.sin(time * 0.17 + 1) * 0.008; }
    const centred = dbg && dbg.centre ? 1 : riding;
    off.x = (W / 2 - zone.cx) * (1 - centred); off.y = (H / 2 - zone.cy) * (1 - centred); camera.setViewOffset(W, H, off.x, off.y, W, H);

    // state
    const inHero = !(cut ? (f < 0.5 ? A.w : B.w) : A.w && B.w);
    gHero.visible = inHero || st.dusk > 0;
    U.uDusk.value = st.dusk; fx.uniforms.uDusk.value = st.dusk;
    sun.intensity = SUN_I * (1 - st.dusk); fill.intensity = 0.04 * K * st.dusk; renderer.toneMappingExposure = Math.pow(duskGain, st.dusk); fx.uniforms.uExpo.value = renderer.toneMappingExposure;
    { const k = st.dusk > 0.5 ? 1 : 0; if (k !== envAt && envs[k]) { envAt = k; scene.environment = envs[k]; } }
    if (ready) {
      const age = (now - bornAt) / 1000;
      for (const n in parts) { const b = base[n], o = parts[n], t = REDUCED || FILM ? 1 : clamp((age - 0.15 - b.order * 0.016) / 1.5), born = 1 - Math.pow(1 - t, 3);
        o.position.copy(b.pos).addScaledVector(b.dir, b.mm * st.pod).addScaledVector(b.all, st.all).addScaledVector(b.dir, 0.12 * (1 - born));
      }
      goggle.visible = st.lens < 0.5; ledge.visible = st.lens < 0.5;
      goggle.rotation.y = st.gy + (inHero && !st.lens ? drag.yaw : 0) + (REDUCED || FILM ? 0 : Math.sin(time * 0.3) * 0.02) + (st.all > 0.01 && !REDUCED && !FILM ? Math.sin(time * 0.22) * 0.18 * st.all : 0);
      goggle.position.y = restY + st.up + (st.up > 0.01 && !REDUCED && !FILM ? Math.sin(time * 0.6) * 0.03 * st.up : 0);
      const sg2 = st.sig; signal.lines.visible = sg2 > 0.01; signal.mat.opacity = sg2 * 0.95; signal.mat.dashOffset = -time * 0.22; signal.nodes.forEach((s) => { s.material.opacity = sg2; });
    }
    // through the lens: firmware frames, changed every few seconds
    fx.uniforms.uLens.value = st.lens; fx.uniforms.uZone.value.set(zone.cx / W, 1 - zone.cy / H, fx.uniforms.uZone.value.z, fx.uniforms.uZone.value.w);
    if (st.lens > 0.01) { const k = Math.floor(time / 3.6) % hudFrames.length, im = hudFrames[k]; if (k !== hudShown && im.complete && im.naturalWidth) { hudCtx.drawImage(im, 0, 0, 1440, 300); hudTex.needsUpdate = true; hudShown = k; }
      const ph = (time / 3.6) % 1; fx.uniforms.uHud.value = st.lens * smooth(ph / 0.08) * smooth((1 - ph) / 0.08); }
    // the mountain's data
    const dv = dbg && dbg.data != null ? dbg.data : st.data; gData.visible = dv > 0.01;
    if (gData.visible) { for (const m of lineMats) m.opacity = m.userData.o * dv; route.material.color.setRGB(1, 0.33 + 0.06 * Math.sin(time * 2), 0.1);
      const tf = (time % 2) / 2; riders.forEach((r, k) => { const ph = (tf - k / 10 + 1) % 1, on = ph < 0.42; r.d.material.opacity = dv; const pop = ph < 0.1 ? 1 + 0.35 * Math.sin(ph / 0.1 * Math.PI) : 1; r.d.scale.setScalar((k === 0 ? 0.021 : 0.014) * pop); r.ring.material.opacity = on ? dv * Math.pow(1 - ph / 0.42, 0.7) : 0; const sc = 1 + ph / 0.42 * (k === 0 ? 10 : 8); r.ring.scale.set(sc, sc, sc); }); }
    if (gData.visible) { const r = pick.update(time); tagRaw.w = r.pos; tagSel.w = r.pos; setTag(tagRaw, 'Nearest trail: ' + r.raw); setTag(tagSel, 'Selector: ' + r.sel); }
    // phone and its link to the pod
    phone.visible = st.phone > 0.01; linkPts.visible = phone.visible;
    if (phone.visible) { phone.position.y = lerp(-0.6, 0.36, smooth(st.phone)); const k = Math.floor(time / 2.8) % phoneScreens.length; if (k !== phoneI) { phoneI = k; screenMat.map = phoneScreens[k]; screenMat.needsUpdate = true; }
      const a = linkPts.geometry.attributes.position, p0 = phone.position, p1 = tmpB.copy(podC).applyAxisAngle(V(0, 1, 0), goggle.rotation.y); for (let i = 0; i < a.count; i++) { const t = ((i / a.count) + time * 0.12) % 1; a.setXYZ(i, lerp(p0.x, p1.x, t), lerp(p0.y + 0.3, p1.y, t) + Math.sin(t * Math.PI) * 0.75, lerp(p0.z, p1.z, t)); } a.needsUpdate = true; linkPts.material.opacity = st.phone * 0.9; }
    // last stop: spindrift takes a form
    gCloud.visible = st.cloud > 0.01;
    if (gCloud.visible) { mixT = Math.min(1, mixT + dt / 1.7); pMat.uniforms.uMix.value = mixT; if (!REDUCED) spinA += dt * 0.8; pMat.uniforms.uSpin.value = spinA; pMat.uniforms.uTime.value = REDUCED ? 0 : time; pMat.uniforms.uAlpha.value = smooth((st.cloud - 0.5) / 0.5);
      cloud.rotation.y = Math.PI + drag.yaw + mx * 0.25 + (REDUCED ? 0 : Math.sin(time * 0.25) * 0.22) + (shapeNow === 'goggle' ? -0.32 : 0); cloud.rotation.x = drag.pitch + my * 0.08; }
    snowMat.uniforms.uTime.value = REDUCED ? 0 : time; snowMat.uniforms.uCentre.value.copy(inHero ? hero : camera.position); snowMat.uniforms.uAlpha.value = inHero ? 1 : 0.9 * riding;
    fx.uniforms.uWhite.value = dbg && dbg.white != null ? dbg.white : white; fx.uniforms.uCA.value = 0.0009 + Math.min(vel, 3) * 0.0016; fx.uniforms.uTime.value = time;
    fx.uniforms.uScrim.value.y = lerp(0.22, 0.0, st.lens);           // the page's own veil does most of the work
    if (FILM) FILM.apply(pS, st.lens, time);
    camera.updateProjectionMatrix(); camera.updateMatrixWorld();
    { const near = Math.round(pS), amt = (1 - Math.abs(pS - near) / 0.34) * (1 - riding); layoutTags(near, clamp(amt * 3)); }
    if (FILM) renderer.render(scene, camera); else composer.render();
  }
  captureEnv(); envAt = 0;
  ready = true; bornAt = performance.now();
  doc.classList.remove('no-gl'); doc.classList.add('gl-ready');
  requestAnimationFrame(tick);
  window.__world = { SHOTS, zone, hero, meta, scene, renderer, composer, get p() { return pS; }, camera, ART, look: tmpA, gHero, cG, podC, get restY() { return restY; }, get modelR() { return modelR; }, SUN, setYaw(y) { gHero.rotation.y = y; gHero.updateMatrixWorld(true); captureEnv(); }, sun, ledgeMat };
}
