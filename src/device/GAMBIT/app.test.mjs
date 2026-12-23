// Runs the firmware file itself on a mock Puck with a simulated clock: node --test src/device/GAMBIT/app.test.mjs
// GAMBIT_APP=<file> runs another version of it. The call costs are fitted to the recordings of December 2025 and
// January 2026 (see docs/technical/gambit-firmware-review-2026-12-23.md), so timing here shows what the calls
// add up to; it is not a measurement of a Puck.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createContext, runInContext } from 'node:vm';

const APP = process.env.GAMBIT_APP || new URL('./app.js', import.meta.url);
const COST = { sample: 21, mag: 40, magTemp: 40, light: 9, cap: 9 }; // ms

export function puck() {
  let now = 1000, id = 0;
  const timers = new Map(), packets = [], frames = [], calls = [];
  const spend = (ms) => { now += ms; };
  let magHz = 0;
  const once = (name, value) => { calls.push(name); if (!magHz) spend(COST[name]); return value(); };
  const reading = () => { const n = Math.floor(magHz ? now * magHz / 1000 : now); return { x: n % 997, y: n % 991, z: n % 983 }; };
  class Clock extends Date { static now() { return now; } }
  const quiet = () => {};
  const g = {
    Date: Clock, Math, JSON, Object, String, Uint8Array, DataView, console: { log: quiet },
    LED1: 1, LED2: 2, LED3: 3, BTN: 0, D19: 19, D20: 20,
    digitalWrite: quiet, digitalPulse: quiet, setWatch: quiet, process: { memory: () => ({ usage: 1, total: 2 }) },
    E: { getTemperature: () => 20 }, NRF: { on: quiet, nfcURL: quiet, setAdvertising: quiet, getSecurityStatus: () => ({}) },
    Puck: {
      accel: () => { spend(COST.sample); return { acc: { x: 0, y: 0, z: 8192 }, gyro: { x: 1, y: 2, z: 3 } }; },
      accelOn: (hz) => calls.push(`accelOn ${hz}`), accelOff: () => calls.push('accelOff'),
      mag: () => once('mag', reading), magTemp: () => once('magTemp', () => 21),
      magOn: (hz) => { assert.ok([80, 40, 20, 10, 5].includes(hz)); magHz = hz; calls.push('magOn'); },
      magOff: () => { magHz = 0; calls.push('magOff'); }, magWr: (r, v) => calls.push(`magWr ${r} ${v}`),
      light: () => { spend(COST.light); return 0.3; }, capSense: () => { spend(COST.cap); return 1000; },
      getBatteryPercentage: () => 80,
    },
    Bluetooth: { print: (s) => frames.push(s), write: (b) => packets.push(Uint8Array.from(b)) },
    setTimeout: (f, ms = 0) => { timers.set(++id, { f, at: now + ms }); return id; },
    setInterval: (f, ms) => { timers.set(++id, { f, at: now + ms, every: ms }); return id; },
    clearTimeout: (i) => timers.delete(i), clearInterval: (i) => timers.delete(i),
  };
  g.global = g;
  createContext(g);
  runInContext(readFileSync(APP, 'utf8'), g);
  // timers that fell behind run late, one after another, as on the device
  const run = (ms) => {
    for (const end = now + ms; ;) {
      const next = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
      if (!next || next[1].at > end) { now = Math.max(now, end); return; }
      const [i, t] = next;
      now = Math.max(now, t.at);
      if (t.every) t.at += t.every; else timers.delete(i);
      t.f();
    }
  };
  run(200);
  const samples = () => packets.map((b) => { const v = new DataView(b.buffer); return { t: v.getUint32(20, true), mag: [14, 16, 18].map((o) => v.getInt16(o, true)).join(), mode: b[24] >> 6, z: v.getInt16(6, true) }; });
  return { g, run, samples, calls, frames };
}

test('a stream on a table: even samples, a fresh field in every one, the true mode', () => {
  const p = puck();
  p.g.getData();
  p.run(20000);
  const s = p.samples().slice(20);
  const dt = s.slice(1).map((x, i) => x.t - s[i].t);
  assert.ok(Math.max(...dt) <= 60, `longest gap ${Math.max(...dt)} ms`);
  assert.equal(s.slice(1).filter((x, i) => x.mag === s[i].mag).length, 0);
  assert.equal(p.g.currentMode, 'NORMAL');
  assert.ok(s.every((x) => x.mode === 1 && x.z === 8192));
  assert.equal(p.calls.filter((c) => c === 'magOn').length, 1);
});

test('stopping, by hand or by count, turns the magnetometer off, and only once', () => {
  const p = puck();
  p.g.getData(10);
  p.run(1000);
  p.g.stopData();
  assert.equal(p.samples().length, 10);
  assert.equal(p.calls.filter((c) => c === 'magOn').length, 1);
  assert.equal(p.calls.filter((c) => c === 'magOff').length, 1);
  p.g.getData();
  p.run(31000); // no keepalive: the 30 s limit
  assert.equal(p.calls.filter((c) => c === 'magOff').length, 2);
});

test('each mode is sent as itself', () => {
  for (const [code, mode] of ['LOW_POWER', 'NORMAL', 'HIGH_RES', 'BURST'].entries()) {
    const p = puck();
    p.g.setMode(mode);
    p.g.getData(5);
    p.run(1000);
    assert.deepEqual([...new Set(p.samples().map((x) => x.mode))], [code], mode);
  }
});

test('degauss runs when idle and is refused while streaming', () => {
  const p = puck();
  const n = () => p.calls.filter((c) => c.startsWith('magWr')).length;
  p.run(100);
  assert.equal(n(), 2); // at boot
  p.g.getData();
  assert.equal(p.g.degaussMag(), false);
  p.run(100);
  assert.equal(n(), 2);
  p.g.stopData();
  assert.equal(p.g.degaussMag(), true);
  p.run(100);
  assert.equal(n(), 4);
});
