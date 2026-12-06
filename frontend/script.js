/* Shared recorder helpers. index.html uses the same MIME-selection policy inline. */
window.VoiceShieldRecorder = {
  minimumSeconds: 5,
  selectMimeType() {
    return ["audio/webm;codecs=opus", "audio/wav"].find(
      type => window.MediaRecorder && MediaRecorder.isTypeSupported(type)
    ) || "";
  },
  constraints: {
    channelCount: 1,
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false
  },
  filenameFor(blob) {
    return `live_recording.${blob.type.includes("wav") ? "wav" : "webm"}`;
  }
};
