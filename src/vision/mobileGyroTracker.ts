import type { GyroReading } from '../types/scanner';

interface DeviceOrientationEventWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied'>;
}

interface DeviceMotionEventWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied'>;
}

export function isMobileBrowser(): boolean {
  if (typeof window === 'undefined') return false;
  const coarse = window.matchMedia?.('(pointer: coarse)')?.matches ?? false;
  const ua = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(
    navigator.userAgent
  );
  return coarse || ua;
}

function shortestAngleDiffDeg(next: number, prev: number): number {
  return ((next - prev + 540) % 360) - 180;
}

/**
 * Mobile browser gyroscope + rotation-rate tracker using DeviceOrientationEvent
 * and DeviceMotionEvent with continuous yaw unwrapping and iOS permission handling.
 */
export class MobileGyroTracker {
  private reading: GyroReading = {
    available: false,
    permissionState: 'unknown',
    yaw: 0,
    pitch: 0,
    roll: 0,
    angularVelocityDegSec: 0,
  };

  private listening = false;
  private hasBaseline = false;
  private prevAlpha = 0;
  private unwrappedYawDeg = 0;
  private basePitchDeg = 0;
  private baseRollDeg = 0;
  private lastEventTs = 0;
  private hasMotionRotationRate = false;
  private onUpdate?: (reading: GyroReading) => void;

  constructor(onUpdate?: (reading: GyroReading) => void) {
    this.onUpdate = onUpdate;
    if (typeof window === 'undefined' || !('DeviceOrientationEvent' in window)) {
      this.reading.permissionState = 'unsupported';
    }
  }

  getReading(): GyroReading {
    return { ...this.reading };
  }

  resetBaseline(): void {
    this.hasBaseline = false;
    this.unwrappedYawDeg = 0;
    this.reading.yaw = 0;
    this.reading.pitch = 0;
    this.reading.roll = 0;
  }

  async requestAndStart(): Promise<boolean> {
    if (typeof window === 'undefined' || !('DeviceOrientationEvent' in window)) {
      this.reading.permissionState = 'unsupported';
      this.onUpdate?.(this.getReading());
      return false;
    }

    try {
      const OriCtor = window.DeviceOrientationEvent as unknown as DeviceOrientationEventWithPermission;
      if (typeof OriCtor?.requestPermission === 'function') {
        const res = await OriCtor.requestPermission();
        if (res !== 'granted') {
          this.reading.permissionState = 'denied';
          this.onUpdate?.(this.getReading());
          return false;
        }
      }

      const MotCtor = window.DeviceMotionEvent as unknown as DeviceMotionEventWithPermission;
      if (typeof MotCtor?.requestPermission === 'function') {
        await MotCtor.requestPermission().catch(() => 'denied');
      }

      this.reading.permissionState = 'granted';
      this.startListening();
      return true;
    } catch {
      this.reading.permissionState = 'denied';
      this.onUpdate?.(this.getReading());
      return false;
    }
  }

  startListening(): void {
    if (this.listening || typeof window === 'undefined') return;
    this.listening = true;
    window.addEventListener('deviceorientation', this.handleOrientation);
    window.addEventListener('devicemotion', this.handleMotion);
  }

  stopListening(): void {
    if (!this.listening || typeof window === 'undefined') return;
    this.listening = false;
    window.removeEventListener('deviceorientation', this.handleOrientation);
    window.removeEventListener('devicemotion', this.handleMotion);
  }

  private handleOrientation = (event: DeviceOrientationEvent): void => {
    if (event.alpha === null || event.beta === null || event.gamma === null) return;

    const now = performance.now();
    const alpha = event.alpha; // 0..360 compass/yaw around Z
    const beta = event.beta; // -180..180 front/back tilt
    const gamma = event.gamma; // -90..90 left/right tilt

    // Compensate for portrait vs landscape mobile hold
    const screenAngle = window.screen?.orientation?.angle ?? 0;
    let rawPitch = beta;
    let rawRoll = gamma;
    if (screenAngle === 90) {
      rawPitch = -gamma;
      rawRoll = beta;
    } else if (screenAngle === -90 || screenAngle === 270) {
      rawPitch = gamma;
      rawRoll = -beta;
    }

    if (!this.hasBaseline) {
      this.hasBaseline = true;
      this.prevAlpha = alpha;
      this.unwrappedYawDeg = 0;
      this.basePitchDeg = rawPitch;
      this.baseRollDeg = rawRoll;
      this.lastEventTs = now;
      this.reading.available = true;
      this.reading.permissionState = 'granted';
      this.onUpdate?.(this.getReading());
      return;
    }

    const dAlpha = shortestAngleDiffDeg(alpha, this.prevAlpha);
    this.prevAlpha = alpha;
    this.unwrappedYawDeg += dAlpha;

    const pitchDeg = Math.max(-65, Math.min(65, rawPitch - this.basePitchDeg));
    const rollDeg = Math.max(-35, Math.min(35, rawRoll - this.baseRollDeg));

    if (!this.hasMotionRotationRate && this.lastEventTs > 0) {
      const dt = Math.max(0.01, (now - this.lastEventTs) / 1000);
      const instantDegSec = Math.abs(dAlpha) / dt;
      this.reading.angularVelocityDegSec =
        this.reading.angularVelocityDegSec * 0.7 + instantDegSec * 0.3;
    }
    this.lastEventTs = now;

    const degToRad = Math.PI / 180;
    this.reading.available = true;
    this.reading.yaw = this.unwrappedYawDeg * degToRad;
    this.reading.pitch = pitchDeg * degToRad;
    this.reading.roll = rollDeg * degToRad * 0.35;

    this.onUpdate?.(this.getReading());
  };

  private handleMotion = (event: DeviceMotionEvent): void => {
    const rr = event.rotationRate;
    if (!rr) return;
    const alphaRate = rr.alpha ?? 0;
    const betaRate = rr.beta ?? 0;
    const gammaRate = rr.gamma ?? 0;
    const mag = Math.hypot(alphaRate, betaRate, gammaRate);
    if (Number.isFinite(mag)) {
      this.hasMotionRotationRate = true;
      this.reading.angularVelocityDegSec =
        this.reading.angularVelocityDegSec * 0.65 + mag * 0.35;
    }
  };
}
