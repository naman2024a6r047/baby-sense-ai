/**
 * Convert any browser-recorded or uploaded audio Blob into 16 kHz mono 16-bit PCM WAV
 * so mobile (iOS Safari MP4/AAC, Android WebM) and desktop browsers work seamlessly
 * without requiring server-side ffmpeg.
 */

const TARGET_SAMPLE_RATE = 16000;

function writeAscii(view, offset, text) {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

export function encodeMonoPcmWav(floatSamples, sampleRate = TARGET_SAMPLE_RATE) {
  const numSamples = floatSamples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // Byte rate
  view.setUint16(32, 2, true); // Block align
  view.setUint16(34, 16, true); // Bits per sample
  writeAscii(view, 36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const clamped = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

export function extractWaveformBars(floatSamples, barCount = 48) {
  if (!floatSamples || floatSamples.length === 0) {
    return Array.from({ length: barCount }, () => 0.08);
  }
  const blockSize = Math.max(1, Math.floor(floatSamples.length / barCount));
  const bars = [];
  for (let i = 0; i < barCount; i += 1) {
    const start = i * blockSize;
    const end = Math.min(floatSamples.length, start + blockSize);
    let peak = 0;
    for (let j = start; j < end; j += 1) {
      const abs = Math.abs(floatSamples[j]);
      if (abs > peak) peak = abs;
    }
    bars.push(Math.max(0.06, Math.min(1, peak)));
  }
  return bars;
}

export async function prepareWavBlob(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    return { wavBlob: blob, bars: extractWaveformBars(null), durationSec: 0 };
  }

  const ctx = new AudioCtx();
  try {
    const arrayBuffer = await blob.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const durationSec = decoded.duration;
    const targetLen = Math.max(1, Math.ceil(durationSec * TARGET_SAMPLE_RATE));

    const offline = new OfflineAudioContext(1, targetLen, TARGET_SAMPLE_RATE);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start(0);

    const rendered = await offline.startRendering();
    const channelData = rendered.getChannelData(0);
    const wavBlob = encodeMonoPcmWav(channelData, TARGET_SAMPLE_RATE);
    const bars = extractWaveformBars(channelData, 48);

    return { wavBlob, bars, durationSec };
  } finally {
    await ctx.close().catch(() => {});
  }
}
