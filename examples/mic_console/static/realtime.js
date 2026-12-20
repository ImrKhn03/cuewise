// The room guard the measurement scripts in eval/ and training/model/ replay. The console page no longer runs it:
// in Agent mode the model's own speech detector and room filter work inside the Pipecat engine.
// One instance per microphone. It measures each packet's loudness against the caller's own voice: a far sound does
// not start a turn or stop the agent, and is not sent to speech-to-text.
export class RoomGuard {
  constructor() {
    this.voice = -40;
    this.floor = -72;
    this.tail = 0;
    this.playback = [];
    this.resetTurn();
  }
  resetTurn() {
    this.recent = [];
    this.count = 0;
  }
  filter(packet) {
    const levels = [];
    for (let i = 0; i < 512; i += 128) {
      let energy = 0;
      for (let j = i; j < i + 128; j++) energy += packet.mic[j] ** 2;
      levels.push(10 * Math.log10(1e-10 + energy / 128 / 32768 ** 2));
    }
    // An isolated click in one 8 ms interval cannot establish a voice.
    levels.sort((a, b) => a - b);
    const level = levels[2];
    this.floor += (level < this.floor ? 0.15 : 0.006) * (level - this.floor);
    const threshold = Math.max(-53, Math.min(-40, this.voice - 21), Math.min(-45, this.floor + 9));
    packet.near = level >= threshold;
    let pass = packet.near || packet.playing;
    if (packet.playing) {
      this.playback.push(packet.near);
      if (this.playback.length > 27) this.playback.shift();
      packet.veto = this.playback.filter(Boolean).length < 4;
    } else {
      this.playback.length = 0;
    }
    if (packet.near) {
      this.tail = 5;
      if (!packet.playing) this.voice += (level > this.voice ? 0.15 : 0.018) * (level - this.voice);
    } else if (this.tail > 0) {
      this.tail--;
      pass = true;
    }
    // Only speech-to-text loses the far sounds; Cuewise always hears the microphone as it is.
    packet.pass = pass;
    this.threshold = threshold;
  }
  // Account for the packet only after its detector frame returns. A batch
  // can straddle a reply boundary and must never lend it future evidence.
  observe(near) {
    this.recent.push(near);
    if (this.recent.length > 27) this.recent.shift();
    this.count += Number(near);
  }
  get speech() { return this.count >= 4; }
  get overlap() { return this.recent.filter(Boolean).length >= 4; }
}
