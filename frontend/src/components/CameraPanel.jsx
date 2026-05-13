import React, { useCallback, useEffect, useRef, useState } from 'react';

import WebcamCapture from './WebcamCapture';
import { startWebRtcSession } from '../services/webrtcClient';
import { DETECTING_PHRASE } from '../utils/signSpeech';

/**
 * Orchestrates WebRTC vs REST: on detection start, try WebRTC; on failure or disconnect, REST polling resumes.
 */
const CameraPanel = ({ onDetection, isActive, transport, onTransportChange, onFpsSample }) => {
  const streamRef = useRef(null);
  const sessionRef = useRef(null);
  const startGenRef = useRef(0);
  const [useRestPolling, setUseRestPolling] = useState(true);
  const [handOverlay, setHandOverlay] = useState(null);
  const stableRef = useRef({ phrase: null, count: 0, lastEmitted: null, lastConfidence: 0 });

  const emitStableDetection = useCallback(
    (payload) => {
      if (!payload) return;
      const phrase = payload.phrase || '';

      if (!phrase || phrase === DETECTING_PHRASE) {
        if (stableRef.current.lastEmitted !== DETECTING_PHRASE) {
          stableRef.current = { phrase: null, count: 0, lastEmitted: DETECTING_PHRASE, lastConfidence: 0 };
          onDetection(payload);
        } else {
          stableRef.current.phrase = null;
          stableRef.current.count = 0;
        }
        return;
      }

      if (stableRef.current.phrase !== phrase) {
        stableRef.current.phrase = phrase;
        stableRef.current.count = 1;
        return;
      }

      stableRef.current.count += 1;
      if (stableRef.current.count < 2) return;

      const nextConfidence = Number(payload.confidence) || 0;
      const delta = Math.abs(nextConfidence - (stableRef.current.lastConfidence || 0));
      const shouldEmit = stableRef.current.lastEmitted !== phrase || delta >= 0.05;

      if (!shouldEmit) return;

      stableRef.current.lastEmitted = phrase;
      stableRef.current.lastConfidence = nextConfidence;
      onDetection(payload);
    },
    [onDetection]
  );

  const stopWebRtc = useCallback(() => {
    try {
      sessionRef.current?.close();
    } catch {
      /* ignore */
    }
    sessionRef.current = null;
    stableRef.current = { phrase: null, count: 0, lastEmitted: null, lastConfidence: 0 };
    setUseRestPolling(true);
    onTransportChange?.('rest');
  }, [onTransportChange]);

  const onPred = useCallback(
    (msg) => {
      if (!msg?.success) return;
      const c = Number(msg.confidence) ?? 0;
      const confidence01 = c > 1 ? c / 100 : c;
      if (Array.isArray(msg.hand_bbox_norm) && msg.hand_bbox_norm.length === 4) {
        setHandOverlay({
          bbox: msg.hand_bbox_norm,
          landmarks: Array.isArray(msg.hand_landmarks_norm) ? msg.hand_landmarks_norm : null,
        });
      } else {
        setHandOverlay(null);
      }
      emitStableDetection({
        phrase: msg.prediction,
        confidence: confidence01,
        allPredictions: Array.isArray(msg.predictions) ? msg.predictions : [],
        timestamp: new Date().toISOString(),
        processingTimeMs: undefined,
        minConfidence: undefined,
      });
    },
    [emitStableDetection]
  );

  const handleCapturingChange = useCallback(
    async (capturing) => {
      if (!capturing) {
        stopWebRtc();
        return;
      }

      const gen = ++startGenRef.current;
      const stream = streamRef.current;
      if (!stream) {
        setUseRestPolling(true);
        onTransportChange?.('rest');
        return;
      }

      try {
        const session = await startWebRtcSession(stream, onPred, {
          onFallback: () => {
            sessionRef.current = null;
            setUseRestPolling(true);
            onTransportChange?.('rest');
          },
        });
        if (gen !== startGenRef.current) {
          session.close();
          return;
        }
        sessionRef.current = session;
        setUseRestPolling(false);
        onTransportChange?.('webrtc');
      } catch (e) {
        if (gen !== startGenRef.current) return;
        console.warn('WebRTC session failed, using REST polling', e);
        sessionRef.current = null;
        setUseRestPolling(true);
        onTransportChange?.('rest');
      }
    },
    [onPred, onTransportChange, stopWebRtc]
  );

  const handleUserMedia = useCallback((stream) => {
    streamRef.current = stream;
  }, []);

  useEffect(() => () => stopWebRtc(), [stopWebRtc]);

  useEffect(() => {
    if (useRestPolling) {
      setHandOverlay(null);
    }
  }, [useRestPolling]);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-sm text-gray-400 px-1">
        <span>Camera</span>
        <span className="rounded-full bg-gray-800 px-2 py-0.5 border border-gray-700">
          transport: <span className="text-gray-200 font-mono">{transport}</span>
        </span>
      </div>
      <WebcamCapture
        onDetection={onDetection}
        isActive={isActive}
        onUserMedia={handleUserMedia}
        useRestPolling={useRestPolling}
        onCapturingChange={handleCapturingChange}
        onFpsSample={onFpsSample}
        handOverlay={handOverlay}
      />
    </div>
  );
};

export default CameraPanel;
