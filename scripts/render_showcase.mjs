#!/usr/bin/env node
// Deterministic 20s 1920x1080 60fps showcase render.
// Serves the project root on an ephemeral localhost port, launches an ISOLATED headless Chrome
// (own temp profile, pipe transport — no remote-debugging port), calls window.__renderAt(t)
// for every frame and pipes PNG frames straight into ffmpeg.
//   node scripts/render_showcase.mjs [--frames N] [--check]   (--check: console-error smoke test only)
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const FPS = 60, DUR = 24.0, W = 1920, H = 1080;
const args = process.argv.slice(2);
const FRAMES = args.includes('--frames') ? +args[args.indexOf('--frames') + 1] : Math.round(FPS * DUR);
const CHECK = args.includes('--check');
const OUT = path.join(ROOT, 'output', 'cece_nb3_live2d_25d_v6_60fps.mp4');
const KEY_T = [0.6, 2.0, 3.5, 5.4, 7.4, 10.2, 15.6, 19.4, 21.6, 23.0];   // V2: 2 shots per act
const KEY_SHEET = path.join(ROOT, 'qa', 'qa_v6_keyframes.png');

const CHROME = [process.env.CHROME_PATH, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium'].find(p => p && fs.existsSync(p));

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg' };
function serve() {
  const srv = http.createServer((req, res) => {
    const rel = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const fp = path.join(ROOT, rel);
    if (!fp.startsWith(ROOT) || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(fp)] || 'application/octet-stream' });
    fs.createReadStream(fp).pipe(res);
  });
  return new Promise(r => srv.listen(0, '127.0.0.1', () => r(srv)));
}

const srv = await serve();
const port = srv.address().port;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'cece-render-'));
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: true, pipe: true, userDataDir: profile,
  args: ['--no-first-run', '--no-default-browser-check', '--disable-extensions', '--hide-scrollbars',
         '--force-device-scale-factor=1', '--disable-background-timer-throttling', '--mute-audio'],
  defaultViewport: { width: W, height: H, deviceScaleFactor: 1 },
});
const errors = [];
try {
  const page = await browser.newPage();
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push(String(e)));
  page.on('requestfailed', r => errors.push('requestfailed ' + r.url()));
  await page.goto(`http://127.0.0.1:${port}/app/index.html?clean=1&mode=reel`, { waitUntil: 'load' });
  await page.evaluate(() => window.__ready);
  await page.evaluate(() => { window.__capture = true; });
  await new Promise(r => setTimeout(r, 300));
  if (CHECK) {
    const SHOTS = { live: 'qa_mode_live', char: 'qa_mode_char_explode', scene: 'qa_mode_scene_explode', perception: 'qa_mode_perception', reel: 'qa_mode_reel' };
    for (const m of Object.keys(SHOTS)) {
      await page.evaluate(m => { window.__capture = false; window.__setMode(m); }, m);
      await new Promise(r => setTimeout(r, 2400));
      await page.screenshot({ path: path.join(ROOT, 'qa', `${SHOTS[m]}.png`) });
    }
    // V5 full-body pose QA: 4 poses rendered by the same rig, stitched 2x2
    await page.evaluate(() => { window.__capture = true; });
    const pdir = fs.mkdtempSync(path.join(os.tmpdir(), 'cece-poses-'));
    const pf = [];
    for (let i = 0; i < 4; i++) {
      const b64 = await page.evaluate(i => { window.__poseQA(i); const u = document.getElementById('stage').toDataURL('image/png'); return u.slice(u.indexOf(',') + 1); }, i);
      const fp = path.join(pdir, 'pose_' + i + '.png'); fs.writeFileSync(fp, Buffer.from(b64, 'base64')); pf.push(fp);
    }
    execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...pf.flatMap(f => ['-i', f]), '-filter_complex',
      '[0:v]scale=1280:720[a];[1:v]scale=1280:720[b];[2:v]scale=1280:720[c];[3:v]scale=1280:720[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[out]',
      '-map', '[out]', '-frames:v', '1', path.join(ROOT, 'qa', 'qa_skeleton_poses.png')]);
    fs.rmSync(pdir, { recursive: true, force: true });
    console.log(JSON.stringify({ consoleErrors: errors }));
  } else {
    // video frames: high-quality JPEG (fast encode, visually lossless before x264 crf17); keyframes: PNG
    const grab = (t, png = false) => page.evaluate((t, png) => {
      window.__renderAt(t);
      const u = png ? document.getElementById('stage').toDataURL('image/png') : document.getElementById('stage').toDataURL('image/jpeg', 0.96);
      return u.slice(u.indexOf(',') + 1);
    }, t, png);
    fs.mkdirSync(path.dirname(OUT), { recursive: true });
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-',
      '-vf', 'scale=in_range=pc:out_range=tv,format=yuv420p', '-color_range', 'tv',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p', '-r', String(FPS),
      '-movflags', '+faststart', OUT], { stdio: ['pipe', 'inherit', 'inherit'] });
    const done = new Promise((res, rej) => ff.on('close', c => c === 0 ? res() : rej(new Error('ffmpeg exit ' + c))));
    const t0 = Date.now();
    for (let f = 0; f < FRAMES; f++) {
      const buf = Buffer.from(await grab(f / FPS), 'base64');
      if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
      if (f % 120 === 0) console.log(`frame ${f}/${FRAMES}  ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    }
    ff.stdin.end(); await done;
    // keyframe contact sheet (rendered directly from the same deterministic renderer)
    const kdir = fs.mkdtempSync(path.join(os.tmpdir(), 'cece-keys-'));
    const files = [];
    for (const t of KEY_T) { const fp = path.join(kdir, `k_${t.toFixed(1)}.png`); fs.writeFileSync(fp, Buffer.from(await grab(t, true), 'base64')); files.push(fp); }
    const filter = files.map((_, i) => `[${i}:v]scale=768:432,drawtext=text='t=${KEY_T[i].toFixed(1)}s':x=16:y=12:fontsize=30:fontcolor=white:box=1:boxcolor=0x301224@0.75:boxborderw=8[v${i}]`).join(';')
      + ';' + files.map((_, i) => `[v${i}]`).join('') + `xstack=inputs=10:layout=0_0|w0_0|w0+w1_0|w0+w1+w2_0|w0+w1+w2+w3_0|0_h0|w0_h0|w0+w1_h0|w0+w1+w2_h0|w0+w1+w2+w3_h0[out]`;
    try {
      execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...files.flatMap(f => ['-i', f]), '-filter_complex', filter, '-map', '[out]', '-frames:v', '1', KEY_SHEET]);
    } catch (e) { // drawtext may be unavailable in some ffmpeg builds -> plain grid
      execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...files.flatMap(f => ['-i', f]), '-filter_complex',
        filter.replace(/,drawtext=[^\[]*/g, ''), '-map', '[out]', '-frames:v', '1', KEY_SHEET]);
    }
    fs.rmSync(kdir, { recursive: true, force: true });
    console.log(JSON.stringify({ frames: FRAMES, seconds: (Date.now() - t0) / 1000, out: OUT, consoleErrors: errors }));
  }
} finally {
  await browser.close();
  srv.close();
  fs.rmSync(profile, { recursive: true, force: true });
}
