/**
 * Browser audio recorder using MediaRecorder API.
 * Provides global startRecording() and stopRecording() functions
 * for use with Reflex rx.call_script().
 *
 * Wrapped in a guard so re-injection by Reflex does not throw
 * "Can't create duplicate variable" errors.
 */
if (!window._recorderInitialized) {
  window._recorderInitialized = true;
  window._mediaRecorder = null;
  window._audioChunks = [];
  window._resolveStop = null;

  window.startRecording = async function startRecording() {
    if (window._mediaRecorder && window._mediaRecorder.state === "recording") {
      return false;
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    window._audioChunks = [];

    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "audio/webm";

    window._mediaRecorder = new MediaRecorder(stream, { mimeType });

    window._mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        window._audioChunks.push(event.data);
      }
    };

    window._mediaRecorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());

      const blob = new Blob(window._audioChunks, { type: mimeType });
      const reader = new FileReader();
      reader.onloadend = () => {
        if (window._resolveStop) {
          window._resolveStop(reader.result);
          window._resolveStop = null;
        }
      };
      reader.readAsDataURL(blob);
    };

    window._mediaRecorder.start(250);
    return true;
  };

  window.stopRecording = async function stopRecording() {
    if (!window._mediaRecorder || window._mediaRecorder.state !== "recording") {
      return "";
    }

    return new Promise((resolve) => {
      window._resolveStop = resolve;
      window._mediaRecorder.stop();
    });
  };

  window.isCurrentlyRecording = function isCurrentlyRecording() {
    return window._mediaRecorder && window._mediaRecorder.state === "recording";
  };
}
