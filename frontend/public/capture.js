class TutorCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.sum = 0;
    this.count = 0;
    this.phase = 0;
    this.frame = new Int16Array(320);
    this.offset = 0;
  }

  process(inputs) {
    for (const sample of inputs[0]?.[0] ?? []) {
      this.sum += sample;
      this.count++;
      this.phase += 16000;
      if (this.phase < sampleRate) continue;
      this.phase -= sampleRate;
      const scaled = Math.max(-1, Math.min(1, this.sum / this.count));
      this.frame[this.offset++] = scaled * (scaled < 0 ? 32768 : 32767);
      this.sum = 0;
      this.count = 0;
      if (this.offset === this.frame.length) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Int16Array(320);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor("tutor-capture", TutorCapture);
