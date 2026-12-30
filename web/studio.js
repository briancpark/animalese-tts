"use strict";

const $ = selector => document.querySelector(selector);
const text = $("#text");
const pitch = $("#pitch");
const speed = $("#speed");
const volume = $("#volume");
const play = $("#play");
const seek = $("#seek");
const loop = $("#loop");
const download = $("#download");
const canvas = $("canvas");
const phrases = [
  text.value,
  "I caught a butterfly bigger than my hat!",
  "Do you want to go fishing with me?",
  "The peaches are ripe. Let's make a pie!",
  "I saw a shooting star last night!",
  "Meet me by the river after lunch.",
  "Good morning! Did you sleep well?",
];

let audio, gain;
let clip, pending, debounce;
let source, startedAt, frame;
let offset = 0;
let bars = [];

function notice(message = "") {
  $("#message").textContent = message;
  $("#message").hidden = !message;
}

function position() {
  if (!source) return offset;
  const elapsed = audio.currentTime - startedAt;
  return source.loop ? elapsed % clip.buffer.duration : Math.min(elapsed, clip.buffer.duration);
}

function draw() {
  const now = position();
  const duration = clip?.buffer.duration || 0;
  seek.value = now;
  seek.setAttribute("aria-valuetext", now.toFixed(1) + " seconds");
  $("#time").textContent = now.toFixed(1) + " / " + duration.toFixed(1) + "s";
  const context = canvas.getContext("2d");
  const {width, height} = canvas;
  context.clearRect(0, 0, width, height);
  if (!bars.length) return;
  const step = width / bars.length;
  bars.forEach((level, i) => {
    const bar = Math.max(step * 0.6, level * height * 0.92);
    context.fillStyle = i / bars.length < now / duration ? "#067667" : "#66cbb0";
    context.beginPath();
    context.roundRect(i * step, (height - bar) / 2, step * 0.62, bar, step / 2);
    context.fill();
  });
}

function measure() {
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * scale);
  canvas.height = Math.round(canvas.clientHeight * scale);
  const samples = clip?.buffer.getChannelData(0);
  const count = Math.max(1, Math.floor(canvas.clientWidth / 6));
  bars = [];
  if (samples) {
    for (let i = 0; i < count; i++) {
      const start = Math.floor(i * samples.length / count);
      const end = Math.floor((i + 1) * samples.length / count);
      let sum = 0;
      for (let j = start; j < end; j++) sum += samples[j] ** 2;
      bars.push(Math.min(1, Math.sqrt(sum / (end - start)) * 2.2));
    }
  }
  draw();
}
new ResizeObserver(measure).observe(canvas);

function showPlaying(playing) {
  $(".stage").classList.toggle("playing", playing);
  $("#play span").textContent = playing ? "Pause" : "Play";
  $("#play use").setAttribute("href", playing ? "icons.svg#pause" : "icons.svg#play");
}

function stop(at = 0) {
  cancelAnimationFrame(frame);
  if (source) {
    source.onended = null;
    source.stop();
    source.disconnect();
    source = null;
  }
  offset = at;
  showPlaying(false);
  draw();
}

function start() {
  const node = audio.createBufferSource();
  node.buffer = clip.buffer;
  node.loop = loop.getAttribute("aria-pressed") === "true";
  node.connect(gain);
  node.onended = () => { if (source === node) stop(); };
  if (offset >= node.buffer.duration) offset = 0;
  startedAt = audio.currentTime - offset;
  node.start(0, offset);
  source = node;
  showPlaying(true);
  function tick() {
    draw();
    frame = requestAnimationFrame(tick);
  }
  tick();
}

function updateSliders() {
  const pitchLabel = $("input[value=natural]").checked
    ? Math.round(100 * pitch.valueAsNumber / Number(pitch.defaultValue)) + "%"
    : pitch.value + " Hz";
  const values = [pitchLabel, Number(speed.value).toFixed(2).replace(/(\.\d)0$/, "$1") + "×", volume.value + "%"];
  [pitch, speed, volume].forEach((slider, index) => {
    slider.style.setProperty("--pct", (slider.value - slider.min) / (slider.max - slider.min) * 100 + "%");
    slider.setAttribute("aria-valuetext", values[index]);
    slider.nextElementSibling.value = values[index];
  });
  $("#speaker").setAttribute("href", volume.valueAsNumber ? "icons.svg#volume" : "icons.svg#muted");
  if (gain) gain.gain.setTargetAtTime(volume.valueAsNumber / 100, audio.currentTime, 0.01);
}

function enableAudio() {
  if (!audio) {
    audio = new AudioContext();
    gain = audio.createGain();
    gain.gain.value = volume.valueAsNumber / 100;
    gain.connect(audio.destination);
  }
  return audio.resume();
}

async function render(settings, signal) {
  const response = await fetch("/api/synthesize", {
    method: "POST", headers: {"Content-Type":"application/json"},
    body: JSON.stringify(settings), signal
  });
  if (!response.ok) throw new Error("Speech generation failed.");
  const wav = await response.blob();
  const decoder = new OfflineAudioContext(1, 1, 44100);
  const buffer = await decoder.decodeAudioData(await wav.arrayBuffer());
  if (!signal.aborted) {
    clip = {wav, buffer, voice:settings.voice};
    seek.max = buffer.duration;
    seek.disabled = false;
    measure();
    return clip;
  }
}

function prepare() {
  clearTimeout(debounce);
  if (clip) return Promise.resolve(clip);
  if (pending) return pending.result;

  const controller = new AbortController();
  const settings = {
    text: text.value, voice: $("input[name=voice]:checked").value,
    style: $("input[name=style]:checked").value,
    pitch: pitch.valueAsNumber, speed: speed.valueAsNumber
  };
  const timeout = setTimeout(() => controller.abort(), 15000);
  const result = render(settings, controller.signal)
    .catch(() => {
      if (pending?.controller === controller) notice("Couldn't load the voice. Check your connection and press Play to retry.");
    })
    .finally(() => {
      clearTimeout(timeout);
      if (pending?.controller === controller) pending = null;
    });
  pending = {controller, result};
  return result;
}

function edit() {
  clearTimeout(debounce);
  pending?.controller.abort();
  pending = null;
  clip = null;
  stop();
  measure();
  seek.disabled = true;
  const valid = /\p{L}/u.test(text.value);
  play.disabled = download.disabled = !valid;
  $("#counter").textContent = text.value.length + " / 300";
  $("#clear").hidden = !text.value;
  notice(valid ? "" : "Type at least one letter to make a sound.");
  if (valid) debounce = setTimeout(prepare, 240);
}

async function togglePlayback() {
  if (source) return stop(position());
  if (play.disabled || play.hasAttribute("aria-busy")) return;
  if (!volume.valueAsNumber) {
    notice("Volume is at zero. Move the volume slider to hear the voice.");
    return;
  }
  play.setAttribute("aria-busy", "true");
  $("#play span").textContent = "Loading";
  notice();
  try {
    const [ready] = await Promise.all([prepare(), enableAudio()]);
    if (ready && clip === ready) start();
  } catch {
    notice("This browser couldn't play audio. Try Test sound or save the WAV.");
  } finally {
    play.removeAttribute("aria-busy");
    showPlaying(Boolean(source));
  }
}

play.addEventListener("click", togglePlayback);
document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !$("#support").open) {
    event.preventDefault();
    togglePlayback();
  }
});
if (/Mac/.test(navigator.platform)) $("#key").textContent = "⌘";

seek.addEventListener("input", () => {
  const resume = Boolean(source);
  stop(seek.valueAsNumber);
  if (resume) start();
});
loop.addEventListener("click", () => {
  const repeat = loop.getAttribute("aria-pressed") !== "true";
  loop.setAttribute("aria-pressed", repeat);
  if (source) {
    startedAt = audio.currentTime - position();
    source.loop = repeat;
  }
});
download.addEventListener("click", async () => {
  const ready = await prepare();
  if (!ready || ready !== clip) return;
  notice();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(ready.wav);
  link.download = "animalese-" + ready.voice + ".wav";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
});

text.addEventListener("input", edit);
$("#clear").addEventListener("click", () => {
  text.value = "";
  edit();
  text.focus();
});
$("#random").addEventListener("click", () => {
  const choices = phrases.filter(phrase => phrase !== text.value);
  text.value = choices[Math.floor(Math.random() * choices.length)];
  edit();
});
$(".styles").addEventListener("change", () => {
  updateSliders();
  edit();
});
$(".presets").addEventListener("change", event => {
  const voice = event.target.value;
  $("#face").setAttribute("href", "friends.svg#" + voice);
  $(".character").dataset.voice = voice;
  edit();
});
for (const slider of [pitch, speed, volume]) {
  slider.addEventListener("input", () => {
    updateSliders();
    if (slider !== volume) edit();
    else if (!play.disabled) notice();
  });
}
$("#reset").addEventListener("click", () => {
  for (const slider of [pitch, speed, volume]) slider.value = slider.defaultValue;
  updateSliders();
  edit();
});

$("#help").addEventListener("click", () => $("#support").showModal());
$("#dismiss").addEventListener("click", () => $("#support").close());
async function testSound() {
  if (source) stop(position());
  const buttons = document.querySelectorAll(".sound-test");
  const highlight = active => buttons.forEach(button => {
    button.classList.toggle("testing", active);
    button.disabled = active;
  });
  highlight(true);
  try {
    await enableAudio();
    const oscillator = audio.createOscillator();
    const envelope = audio.createGain();
    const now = audio.currentTime;
    oscillator.frequency.setValueAtTime(510, now);
    oscillator.frequency.exponentialRampToValueAtTime(760, now + 0.18);
    envelope.gain.setValueAtTime(0, now);
    envelope.gain.linearRampToValueAtTime(0.22, now + 0.02);
    envelope.gain.exponentialRampToValueAtTime(0.0001, now + 0.62);
    oscillator.connect(envelope).connect(audio.destination);
    oscillator.onended = () => highlight(false);
    oscillator.start();
    oscillator.stop(now + 0.63);
  } catch {
    highlight(false);
    $("#support").close();
    notice("Your browser blocked playback. Check this site's sound permissions.");
  }
}
document.querySelectorAll(".sound-test").forEach(button => button.addEventListener("click", testSound));
updateSliders();
edit();
