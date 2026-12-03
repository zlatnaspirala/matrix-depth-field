import * as THREE from 'three';
import type { GyroReading } from '../types/scanner';

interface DeviceOrientationEventWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied'>;
}

interface DeviceMotionEventWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied'>;
}

const _zee = new THREE.Vector3(0, 0, 1);
const _euler = new THREE.Euler();
const _q0 = new THREE.Quaternion();
const _q1 = new THREE.Quaternion(-Math.sqrt(0.5), 0, 0, Math.sqrt(0.5)); // -PI/2 around X
const _qCurrent = new THREE.Quaternion();
const _qRelative = new THREE.Quaternion();
const _outEuler = new THREE.Euler(0, 0, 0, 'YXZ');

export function isMobileBrowser(): boolean {
  if (typeof window === 'undefined') return false;
  const coarse = window.matchMedia?.('(pointer: coarse)')?.matches ?? false;
  const ua = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(
    navigator.userAgent
  );
  return coarse || ua;
}

function shortestAngleDiffRad(next: number, prev: number): number {
  let d = next - prev;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}

/**
 * Mobile browser gyroscope + rotation-rate tracker using exact W3C DeviceOrientation
 * quaternion conversion (singularity-free when holding phone upright) + continuous yaw unwrap.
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
  private baseQuatInv = new THREE.Quaternion();
  private prevRelYaw = 0;
  private unwrappedYaw = 0;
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
    this.prevRelYaw = 0;
    this.unwrappedYaw = 0;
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
    const degToRad = Math.PI / 180;
    const alpha = event.alpha * degToRad;
    const beta = event.beta * degToRad;
    const gamma = event.gamma * degToRad;
    const orient = (window.screen?.orientation?.angle ?? 0) * degToRad;

    // Exact W3C DeviceOrientation -> Three.js YXZ camera quaternion (zero gimbal lock upright)
    _euler.set(beta, alpha, -gamma, 'YXZ');
    _qCurrent.setFromEuler(_euler);
    _qCurrent.multiply(_q1);
    _q0.setFromAxisAngle(_zee, -orient);
    _qCurrent.multiply(_q0);

    if (!this.hasBaseline) {
      this.hasBaseline = true;
      this.baseQuatInv.copy(_qCurrent).invert();
      this.prevRelYaw = 0;
      this.unwrappedYaw = 0;
      this.lastEventTs = now;
      this.reading.available = true;
      this.reading.permissionState = 'granted';
      this.reading.yaw = 0;
      this.reading.pitch = 0;
      this.reading.roll = 0;
      this.onUpdate?.(this.getReading());
      return;
    }

    _qRelative.multiplyQuaternions(this.baseQuatInv, _qCurrent);
    _outEuler.setFromQuaternion(_qRelative, 'YXZ');

    const dYaw = shortestAngleDiffRad(_outEuler.y, this.prevRelYaw);
    this.prevRelYaw = _outEuler.y;
    this.unwrappedYaw += dYaw;

    if (!this.hasMotionRotationRate && this.lastEventTs > 0) {
      const dt = Math.max(0.01, (now - this.lastEventTs) / 1000);
      const instantDegSec = Math.abs((dYaw * 180) / Math.PI) / dt;
      this.reading.angularVelocityDegSec =
        this.reading.angularVelocityDegSec * 0.7 + instantDegSec * 0.3;
    }
    this.lastEventTs = now;

    this.reading.available = true;
    this.reading.yaw = this.unwrappedYaw;
    this.reading.pitch = Math.max(-1.15, Math.min(1.15, _outEuler.x));
    this.reading.roll = Math.max(-0.6, Math.min(0.6, _outEuler.z));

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
