// Causal foreground evidence for the v0.9.8 preview. One history per caller.
// All weights come from the loaded Full file. No speech or identity is retained.
import { RoomGuard as LevelGuard } from './realtime.js';

export const WIDTH = 40;
const clip = (x, a, b) => Math.max(a, Math.min(b, x));
const db = power => 10 * Math.log10(power + 1e-10);

function stats(x) {
  let energy = 0, first = 0, second = 0, crossings = 0, peak = 0, prev = 0, diff = 0;
  const sub = [0, 0, 0, 0];
  for (let i = 0; i < 512; i++) {
    const v = x[i] / 32768, p = v * v, d = v - prev;
    energy += p;
    sub[i >> 7] += p;
    peak = Math.max(peak, p);
    crossings += Number(v * prev < 0);
    first += d * d;
    second += (d - diff) ** 2;
    diff = d;
    prev = v;
  }
  const level = db(energy / 512);
  sub.sort((a, b) => a - b);
  return [level, db(sub[2] / 128), db(sub[3] / 128) - db(sub[0] / 128), db(peak) - level,
    db((first + 1e-9) / (energy + 1e-9)), db((second + 1e-9) / (first + 1e-9)), crossings / 512];
}

// Estimate whether the sound repeats at a speech-like period. Only the
// strength of repetition goes into the projection. Discard the period.
function periodicity(mic, samples) {
  let total = 0, mean = 0;
  for (let i=0; i<128; i++) {
    const j = 4*i;
    samples[i] = mic[j]+mic[j+1]+mic[j+2]+mic[j+3];
    mean += samples[i];
  }
  for (let i=0; i<128; i++) {
    samples[i] -= mean/128;
    total += samples[i]*samples[i];
  }
  let left = total, right = total, best = 0, average = 0;
  for (let lag=1; lag<=54; lag++) {
    left -= samples[128-lag]**2;
    right -= samples[lag-1]**2;
    if (lag<9) continue;
    let dot = 0;
    for (let i=lag; i<128; i++) dot += samples[i-lag]*samples[i];
    const r = dot/Math.sqrt(Math.max(0,left*right)+1);
    best = Math.max(r,best);
    average += Math.abs(r);
  }
  return [best,average/46];
}

export class PacketEvidence {
  constructor() {
    this.level = -52;
    this.rows = [];
    this.scratch = new Float64Array(128);
    this.strength = -52;
    this.falloff = -80;
  }
  step(mic) {
    const row = stats(mic), [level,mid,spread,crest,slope,bend,rate] = row;
    const [period,mean] = periodicity(mic,this.scratch);
    row.push(period,mean);
    this.rows.push(row);
    if (this.rows.length > 16) this.rows.shift();
    const n = this.rows.length;
    const window = (width) => {
      let lo = 0, hi = -100, total = 0, high = 0, shape = 0, avg = 0;
      const first = Math.max(0,n-width), size = n-first;
      for (let i=first; i<n; i++) {
        const r = this.rows[i];
        hi = Math.max(hi,r[0]);
        lo = Math.min(lo,r[0]);
        total += r[0];
        high += r[4];
        shape += r[2];
        if (i > first) avg += Math.abs(r[0]-this.rows[i-1][0]);
      }
      return [hi,lo,total/size, high/size, shape/size, avg/size];
    };
    const a = window(4), b = window(16);
    // A loud click cannot set the reference alone. Slow decay permits a
    // microphone level change without treating every soft syllable as an onset.
    if (n >= 3) {
      const med = this.rows.slice(-3).map(v => v[1]).sort((x,y) => x-y)[1];
      this.level = clip(Math.max(this.level-.06,med),-52,-14);
    }
    const ref = this.level;
    let high = 0, avg = 0, harmonic = 0, slopeVar = 0, highest = -100, second = -100;
    for (const r of this.rows) {
      high = Math.max(high,r[7]);
      avg += r[7];
      harmonic += r[8];
      slopeVar += Math.abs(r[4]-b[3]);
      if (r[0] >= highest) { second = highest; highest = r[0]; }
      else second = Math.max(second,r[0]);
    }
    this.strength = clip(Math.max(this.strength-.025,a[2]),-52,-16);
    this.falloff += (level < this.falloff ? .2 : .01)*(level-this.falloff);
    return [level,mid,spread,crest,slope,bend,rate,ref,level-ref,
      a[0]-ref,a[2]-ref,b[0]-ref,b[2]-ref,a[0]-a[1],b[0]-b[1],a[3],b[3],a[4],b[4],
      a[5],b[5],level-a[2],level-b[2],a[2]-b[2],
      period,mean,period-mean,high,avg/n,harmonic/n,slopeVar/n,this.strength,
      a[2]-this.strength,level-this.strength,a[0]-this.strength,second-ref,
      Math.min(level,b[0]-4)-ref,level-this.falloff,b[2]-this.falloff,
      Math.max(level-ref,-24)];
  }
}

export function score(row, params) {
  let y = params.bias;
  for (let i=0; i<WIDTH; i++) {
    const z = clip((row[i]-params.center[i])*params.inv[i],-3,3);
    y += z*params.linear[i]+Math.abs(z)*params.abs[i]+z*z*params.square[i];
  }
  return y;
}

export class RoomGuard extends LevelGuard {
  constructor(params) {
    super();
    if (params?.layout !== 'foreground_v2' || !Number.isFinite(params.bias) ||
        ['center','inv','linear','abs','square'].some(k => !Array.isArray(params[k]) ||
          params[k].length !== WIDTH || !params[k].every(Number.isFinite))) throw new Error('Invalid foreground weights');
    this.params = params;
    this.meter = new PacketEvidence();
  }
  filter(packet) {
    // The calibrated playback detector continues to use its synchronized channels.
    if (packet.playing) return super.filter(packet);
    const y = score(this.meter.step(packet.mic),this.params);
    super.filter(packet);
    packet.near = Boolean(packet.near && y >= 0);
  }
}
