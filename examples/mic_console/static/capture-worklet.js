// Cuts the caller's channel and the agent's playback channel into aligned 512-sample packets (32 ms at 16 kHz).
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.mic = new Int16Array(512);
    this.ref = new Int16Array(512);
    this.filled = 0;
    this.playing = false;
    this.port.onmessage = (event) => { this.playing = Boolean(event.data.playing); };
  }

  process(inputs) {
    const mic = inputs[0][0], ref = inputs[1][0];
    const length = mic ? mic.length : ref ? ref.length : 128;
    for (let i = 0; i < length; i++) {
      this.mic[this.filled] = pcm16(mic ? mic[i] : 0);
      this.ref[this.filled] = pcm16(ref ? ref[i] : 0);
      if (++this.filled === 512) {
        const packet = { mic: this.mic.slice(), ref: this.ref.slice(), playing: this.playing, endTime: (currentFrame + i + 1) / sampleRate };
        this.port.postMessage(packet, [packet.mic.buffer, packet.ref.buffer]);
        this.filled = 0;
      }
    }
    return true;
  }
}

function pcm16(sample) {
  const value = Math.max(-1, Math.min(1, sample));
  return value < 0 ? value * 32768 : value * 32767;
}

registerProcessor('capture', Capture);
