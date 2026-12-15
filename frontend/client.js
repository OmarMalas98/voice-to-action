const get = (id) => document.getElementById(id);
const ui = {
  start: get("start"), stop: get("stop"), codec: get("codec"), status: get("status"),
  hint: get("hint"), voice: get("voice-name"), transcript: get("transcript"),
  tools: get("tools"), diagnostic: get("diagnostic"), detail: get("detail"),
  composer: get("composer"), message: get("message"), send: get("send"),
  panel: document.querySelector(".voice"),
};

const statusText = {
  Listening: ["عم اسمعك", "listening"],
  Thinking: ["عم فكّر", "thinking"],
  "Executing Tool": ["عم نفّذ الإجراء", "tool"],
  Speaking: ["عم احكي", "speaking"],
};
const statusHint = {
  Listening: "احكي، وبعد ما تخلّص اسكت شوي وخلي المحادثة مفتوحة.",
  Thinking: "عم حضّر الرد. خلّي المحادثة مفتوحة.",
  "Executing Tool": "عم نفّذ طلبك.",
  Speaking: "عم احكي. فيك تقاطعني إذا بدّك.",
};
const toolText = {running: "قيد التنفيذ", succeeded: "تمّ", failed: "تعذّر التنفيذ", unknown: "النتيجة غير مؤكّدة"};
const opusConfig = {codec: "opus", sampleRate: 48000, numberOfChannels: 1};
const opusEncoding = {...opusConfig, bitrate: 24000, opus: {format: "opus", frameDuration: 20000}};
let connection = null;
let available = false;
let sessionNotice = "";

function updateControls() {
  const idle = available && (!connection || (connection.ready && !connection.busy && !connection.enablingVoice));
  ui.start.disabled = !idle || !!connection?.stream;
  ui.send.disabled = !idle || !ui.message.value.trim();
  ui.stop.disabled = !connection;
  ui.codec.disabled = !!connection;
}

function interfaceStatus(label, state) {
  ui.status.textContent = label;
  ui.panel.dataset.state = state;
}

function diagnostic(message) {
  ui.detail.textContent = message;
  ui.diagnostic.hidden = !message;
}

async function readiness() {
  if (connection) return;
  try {
    const request = await fetch("/readyz", {cache: "no-store"});
    const result = await request.json();
    if (connection) return;
    available = result.ready === true;
    updateControls();
    ui.voice.textContent = result.profile?.tts ?? "الصوت المحلّي";
    interfaceStatus(available ? "جاهز" : "الخدمة غير جاهزة", "idle");
    if (available) {
      if (!sessionNotice) ui.hint.textContent = "اكتب رسالة أو شغّل الميكروفون واحكي.";
      diagnostic("");
    } else {
      ui.hint.textContent = "عم ننتظر تجهيز النماذج المحلّية.";
      diagnostic(result.detail || "");
    }
  } catch {
    if (connection) return;
    available = false;
    updateControls();
    interfaceStatus("غير متصل", "idle");
    ui.hint.textContent = "الخدمة المحلّية غير متاحة.";
  }
}

async function enableOpus() {
  if (!globalThis.AudioEncoder || !globalThis.AudioDecoder) return;
  try {
    const [encoder, decoder] = await Promise.all([
      AudioEncoder.isConfigSupported(opusEncoding), AudioDecoder.isConfigSupported(opusConfig),
    ]);
    ui.codec.options[1].disabled = !(encoder.supported && decoder.supported);
  } catch {
    ui.codec.options[1].disabled = true;
  }
}

function appendTranscript(role, text, key, final) {
  let entry = key && ui.transcript.querySelector('[data-key="' + key + '"]');
  if (!entry) {
    entry = document.createElement("div");
    entry.className = "message " + role;
    if (key) entry.dataset.key = key;
    const title = document.createElement("strong");
    title.textContent = role === "user" ? "إنت" : "المساعد";
    const line = document.createElement("p");
    line.dir = "auto";
    entry.append(title, line);
    ui.transcript.append(entry);
  }
  const line = entry.querySelector("p");
  line.textContent = final ? text : line.textContent + text;
  while (ui.transcript.childElementCount > 50) ui.transcript.firstElementChild.remove();
  get("transcript-empty").hidden = true;
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
}

function toolEvent(event) {
  let row = Array.from(ui.tools.children).find((node) => node.dataset.call === event.call_id);
  if (!row) {
    row = document.createElement("div");
    row.className = "tool";
    row.dataset.call = event.call_id;
    const name = document.createElement("bdi");
    name.textContent = event.name;
    row.append(name, document.createElement("small"));
    ui.tools.append(row);
  }
  row.dataset.result = event.status;
  row.lastElementChild.textContent = toolText[event.status] || event.status;
  while (ui.tools.childElementCount > 32) ui.tools.firstElementChild.remove();
  get("tools-empty").hidden = true;
  ui.tools.scrollTop = ui.tools.scrollHeight;
}

function signal(state, message) {
  if (state.socket?.readyState === WebSocket.OPEN) state.socket.send(JSON.stringify(message));
}

function end(state, message = "توقّفت المحادثة.") {
  if (connection !== state) return;
  connection = null;
  sessionNotice = message;
  restoreDraft(state);
  if (state.socket) {
    state.socket.onclose = null;
    state.socket.close();
  }
  for (const track of state.stream?.getTracks() ?? []) track.stop();
  if (state.encoder && state.encoder.state !== "closed") state.encoder.close();
  if (state.decoder && state.decoder.state !== "closed") state.decoder.close();
  if (state.context && state.context.state !== "closed") void state.context.close().catch(() => {});
  ui.panel.dataset.speech = "false";
  updateControls();
  ui.hint.textContent = message;
  interfaceStatus(available ? "جاهز" : "غير متصل", "idle");
}

function micFrame(state, payload) {
  if (connection !== state || state.socket.readyState !== WebSocket.OPEN) return;
  if (state.socket.bufferedAmount > 65536) {
    end(state, "اتصال الصوت مزدحم. جرّب تبدأ من جديد.");
    return;
  }
  const packet = new ArrayBuffer(8 + payload.byteLength);
  new DataView(packet).setUint32(4, state.captureSeq++, true);
  new Uint8Array(packet, 8).set(new Uint8Array(payload));
  state.socket.send(packet);
}

function sendSamples(state, samples) {
  if (connection !== state) return;
  if (state.codec === "opus") {
    if (state.encoder.encodeQueueSize > 10) {
      end(state, "ترميز الميكروفون متأخّر. جرّب PCM.");
      return;
    }
    const audio = new AudioData({
      format: "f32", sampleRate: 48000, numberOfChannels: 1, numberOfFrames: samples.length,
      timestamp: state.timestamp, data: samples,
    });
    state.timestamp += 20000;
    try { state.encoder.encode(audio); }
    finally { audio.close(); }
  } else {
    const payload = new ArrayBuffer(samples.length * 2);
    const view = new DataView(payload);
    samples.forEach((sample, index) => view.setInt16(index * 2, Math.round(Math.max(-1, Math.min(1, sample)) * 32767), true));
    micFrame(state, payload);
  }
}

function postAudio(state, turn, samples, rate) {
  if (connection !== state || turn <= state.cutoff) return;
  state.play.port.postMessage({type: "audio", turn, samples, rate}, [samples.buffer]);
}

function receiveAudio(state, buffer) {
  if (buffer.byteLength <= 8) throw new Error("Invalid audio frame");
  const view = new DataView(buffer);
  const turn = view.getUint32(0, true);
  const seq = view.getUint32(4, true);
  if (turn <= state.cutoff) return;
  if (turn !== state.audioTurn) {
    state.audioTurn = turn;
    state.outputSeq = 0;
    if (state.decoder && state.decoder.state !== "closed") state.decoder.close();
    state.decoder = null;
  }
  if (seq !== state.outputSeq++) throw new Error("Out-of-order audio frame");
  if (state.codec === "opus") {
    if (!state.decoder) {
      state.decoder = new AudioDecoder({
        output: (data) => {
          try {
            const samples = new Float32Array(data.numberOfFrames);
            data.copyTo(samples, {planeIndex: 0, format: "f32-planar"});
            postAudio(state, turn, samples, data.sampleRate);
          } finally { data.close(); }
        },
        error: () => end(state, "تعذّر فك ترميز الصوت. جرّب PCM."),
      });
      state.decoder.configure(opusConfig);
    }
    state.decoder.decode(new EncodedAudioChunk({
      type: "key", timestamp: seq * 20000, duration: 20000, data: new Uint8Array(buffer, 8),
    }));
  } else {
    if (buffer.byteLength !== 968) throw new Error("Invalid PCM payload");
    const samples = new Float32Array(480);
    for (let index = 0; index < samples.length; index++) samples[index] = view.getInt16(8 + index * 2, true) / 32768;
    postAudio(state, turn, samples, 24000);
  }
}

function startCapture(state) {
  state.capture = new AudioWorkletNode(state.context, "voice-capture", {
    numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1,
    channelCountMode: "explicit", processorOptions: {rate: state.codec === "opus" ? 48000 : 16000},
  });
  if (state.codec === "opus") {
    state.encoder = new AudioEncoder({
      output: (chunk) => {
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        micFrame(state, bytes.buffer);
      },
      error: () => end(state, "تعذّر ترميز الميكروفون. جرّب PCM."),
    });
    state.encoder.configure(opusEncoding);
  }
  state.capture.port.onmessage = ({data}) => sendSamples(state, data);
  state.source = state.context.createMediaStreamSource(state.stream);
  state.source.connect(state.capture).connect(state.context.destination);
}

async function receive(state, data) {
  if (connection !== state) return;
  if (typeof data !== "string") {
    if (state.play) receiveAudio(state, data);
    return;
  }
  const message = JSON.parse(data);
  if (message.type === "ready") {
    state.ready = true;
    state.codec = message.codec;
    if (state.stream) startCapture(state);
    ui.transcript.replaceChildren();
    get("transcript-empty").hidden = message.history.length > 0;
    for (const item of message.history) appendTranscript(item.role, item.content, null, true);
    ui.voice.textContent = message.voice;
    if (state.outgoing) sendDraft(state);
    updateControls();
    return;
  }
  if (message.type === "tool") {
    toolEvent(message);
    return;
  }
  if (message.type === "control" && message.event === "interrupt") {
    performance.mark("voice-interrupt-received");
    state.cutoff = Math.max(state.cutoff, message.turn_id);
    if (state.decoder && state.decoder.state !== "closed") state.decoder.close();
    state.decoder = null;
    state.play?.port.postMessage({type: "interrupt", turn: message.turn_id});
  } else if (message.type === "control" && message.event === "audio_end") {
    try {
      if (state.audioTurn === message.turn_id && state.decoder?.state === "configured") await state.decoder.flush();
    } catch (error) {
      if (message.turn_id > state.cutoff) throw error;
    }
    if (connection === state && message.turn_id > state.cutoff) {
      state.play?.port.postMessage({type: "end", turn: message.turn_id});
    }
  } else if (message.turn_id > state.cutoff || message.turn_id === 0) {
    if (message.type === "status" && statusText[message.status]) {
      if (message.turn_id === 0 && state.outgoing) return;
      state.busy = message.status !== "Listening" || state.speech;
      updateControls();
      const textIdle = message.status === "Listening" && !state.stream;
      interfaceStatus(...(textIdle ? ["جاهز للكتابة", "idle"] : statusText[message.status]));
      if (!state.turnError || message.status !== "Listening") {
        ui.hint.textContent = textIdle ? "اكتب رسالة أو شغّل الميكروفون واحكي." : statusHint[message.status];
      }
    } else if (message.type === "speech") {
      state.speech = message.active;
      state.busy = true;
      updateControls();
      ui.panel.dataset.speech = String(message.active);
      if (message.active) state.turnError = false;
    } else if (message.type === "transcript") {
      if (message.role === "user" && message.text === state.outgoing) state.outgoing = null;
      appendTranscript(message.role, message.text, message.role + "-" + message.turn_id, message.final);
    } else if (message.type === "error") {
      restoreDraft(state);
      state.turnError = true;
      ui.hint.textContent = message.message;
    }
  }
}

function createConnection() {
  const state = {cutoff: 0, audioTurn: 0, captureSeq: 0, outputSeq: 0, timestamp: 0};
  connection = state;
  updateControls();
  interfaceStatus("جارٍ الاتصال", "idle");
  return state;
}

function openSocket(state) {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  state.socket = new WebSocket(scheme + "//" + location.host + "/v1/voice/live");
  state.socket.binaryType = "arraybuffer";
  state.socket.onopen = () => signal(state, {type: "hello", version: 1, codec: ui.codec.value});
  state.socket.onmessage = ({data}) => {
    void receive(state, data).catch(() => end(state, "في مشكلة بالاتصال المحلّي."));
  };
  state.socket.onclose = () => end(state, "انقطع الاتصال. فيك تبدأ من جديد.");
}

async function begin() {
  if (ui.start.disabled) return;
  const state = connection || createConnection();
  state.enablingVoice = true;
  updateControls();
  ui.hint.textContent = "فعّل الميكروفون واحكي بعد الاتصال.";
  try {
    state.context = new AudioContext({sampleRate: 48000, latencyHint: "interactive"});
    await state.context.resume();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true},
    });
    if (connection !== state) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    state.stream = stream;
    await state.context.audioWorklet.addModule("/static/audio-worklets.js");
    if (connection !== state) return;
    state.play = new AudioWorkletNode(state.context, "voice-playback", {
      numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1],
    });
    state.play.connect(state.context.destination);
    state.play.port.onmessage = ({data}) => {
      if (connection !== state) return;
      if (data.type === "cleared") {
        performance.mark("voice-worklet-cleared");
        signal(state, {type: "interrupt_ack", turn_id: data.turn});
      }
      if (data.turn <= state.cutoff) return;
      if (data.type === "credit") signal(state, {type: "credit", turn_id: data.turn, frames: 1});
      if (data.type === "playback_done") signal(state, {type: "playback_done", turn_id: data.turn});
    };
    if (state.ready) {
      startCapture(state);
      interfaceStatus(...statusText.Listening);
      ui.hint.textContent = statusHint.Listening;
    } else {
      openSocket(state);
    }
  } catch (error) {
    if (connection !== state) return;
    const notice = error.name === "NotAllowedError" ? "الميكروفون مو مسموح. فيك تكمّل بالكتابة." :
      "تعذّر تشغيل الصوت. فيك تكمّل بالكتابة.";
    if (state.ready) {
      for (const track of state.stream?.getTracks() ?? []) track.stop();
      if (state.context && state.context.state !== "closed") void state.context.close().catch(() => {});
      state.stream = null;
      state.play = null;
      state.context = null;
      ui.hint.textContent = notice;
    } else {
      end(state, notice);
    }
  } finally {
    state.enablingVoice = false;
    updateControls();
  }
}

function sendDraft(state) {
  state.turnError = false;
  signal(state, {type: "text", text: state.outgoing});
}

function restoreDraft(state) {
  if (state.outgoing && !ui.message.value) ui.message.value = state.outgoing;
  state.outgoing = null;
}

ui.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  if (ui.send.disabled) return;
  const state = connection || createConnection();
  state.outgoing = ui.message.value.trim();
  ui.message.value = "";
  state.busy = true;
  updateControls();
  if (state.ready) {
    sendDraft(state);
  } else {
    try { openSocket(state); }
    catch { end(state, "تعذّر الاتصال. جرّب تبعت الرسالة مرة تانية."); }
  }
});
ui.message.addEventListener("input", updateControls);
ui.message.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!ui.send.disabled) ui.composer.requestSubmit();
  }
});
ui.start.addEventListener("click", begin);
ui.stop.addEventListener("click", () => {
  if (connection) end(connection, ["thinking", "tool"].includes(ui.panel.dataset.state) ?
    "انتهت المحادثة قبل ما يجهز الرد." : "انتهت المحادثة.");
});
void readiness();
void enableOpus();
setInterval(readiness, 3000);
