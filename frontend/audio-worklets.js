class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.rate = options.processorOptions.rate;
    this.frameLength = this.rate / 50;
    this.frame = new Float32Array(this.frameLength);
    this.index = 0;
    this.width = sampleRate / this.rate;
    this.remaining = this.width;
    this.sum = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    for (const sample of channel) {
      let duration = 1;
      while (duration > 1e-8) {
        const part = Math.min(duration, this.remaining);
        this.sum += sample * part;
        this.remaining -= part;
        duration -= part;
        if (this.remaining < 1e-8) {
          this.frame[this.index++] = this.sum / this.width;
          this.remaining = this.width;
          this.sum = 0;
          if (this.index === this.frameLength) {
            this.port.postMessage(this.frame, [this.frame.buffer]);
            this.frame = new Float32Array(this.frameLength);
            this.index = 0;
          }
        }
      }
    }
    return true;
  }
}

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.finished = null;
    this.cutoff = 0;
    this.offset = 0;
    this.port.onmessage = ({data}) => {
      if (data.type === "interrupt") {
        this.cutoff = Math.max(this.cutoff, data.turn);
        this.queue = this.queue.filter(frame => frame.turn > this.cutoff);
        this.finished = null;
        this.offset = 0;
        this.port.postMessage({type: "cleared", turn: this.cutoff});
      } else if (data.turn > this.cutoff) {
        if (data.type === "audio") this.queue.push(data);
        if (data.type === "end") {
          this.finished = data.turn;
          this.drained();
        }
      }
    };
  }

  drained() {
    if (this.finished !== null && !this.queue.length) {
      this.port.postMessage({type: "playback_done", turn: this.finished});
      this.finished = null;
    }
  }

  process(_inputs, outputs) {
    const channel = outputs[0][0];
    if (!channel) return true;
    for (let index = 0; index < channel.length && this.queue.length; index++) {
      const frame = this.queue[0];
      const current = Math.floor(this.offset);
      const fraction = this.offset - current;
      const currentSample = frame.samples[current];
      const nextSample = frame.samples[current + 1] ?? this.queue[1]?.samples[0] ?? currentSample;
      channel[index] = currentSample + fraction * (nextSample - currentSample);
      this.offset += frame.rate / sampleRate;
      if (this.offset >= frame.samples.length) {
        this.offset -= frame.samples.length;
        this.queue.shift();
        this.port.postMessage({type: "credit", turn: frame.turn});
        if (!this.queue.length) this.offset = 0;
      }
    }
    this.drained();
    return true;
  }
}

registerProcessor("voice-capture", CaptureProcessor);
registerProcessor("voice-playback", PlaybackProcessor);
