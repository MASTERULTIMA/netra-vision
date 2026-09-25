package com.netravision.app.core.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.util.Log
import com.netravision.app.data.model.HazardLevel
import com.netravision.app.domain.geometry.SpatialGeometry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.sin

/**
 * Procedural low-latency stereo audio engine for Phase 1.
 * Synthesizes short stereo tone bursts panned via ILD (Interaural Level Difference)
 * with pacing interval dynamically proportional to obstacle distance.
 *
 * Utilizes a reusable AudioTrack in MODE_STREAM to prevent AudioFlinger track
 * exhaustion and applies smooth attack/decay envelopes to eliminate acoustic clicking.
 */
class AudioAlertEngine(private val scope: CoroutineScope) {

    private var playbackJob: Job? = null
    private var audioTrack: AudioTrack? = null

    @Volatile private var currentAzimuth = 0f
    @Volatile private var currentDistance = 3.5f
    @Volatile private var currentHazard = HazardLevel.CLEAR
    @Volatile private var isPlaying = false

    private val sampleRate = 44100
    private val durationMs = 50

    fun start() {
        if (isPlaying) return
        isPlaying = true
        playbackJob = scope.launch(Dispatchers.Default) {
            while (isActive && isPlaying) {
                if (currentHazard != HazardLevel.CLEAR) {
                    playStereoBeep(currentAzimuth, currentHazard)
                }
                val interval = SpatialGeometry.calculateBeepIntervalMs(currentDistance)
                delay(interval)
            }
        }
    }

    fun updateObstacle(azimuth: Float, distance: Float, hazard: HazardLevel) {
        currentAzimuth = azimuth
        currentDistance = distance
        currentHazard = hazard
    }

    fun stop() {
        isPlaying = false
        playbackJob?.cancel()
        playbackJob = null
        releaseTrack()
    }

    private fun getOrCreateTrack(): AudioTrack? {
        if (audioTrack != null) return audioTrack
        return try {
            val minBufferSize = AudioTrack.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_OUT_STEREO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            val bufferSize = minBufferSize.coerceAtLeast(sampleRate * 2 * 2 * 100 / 1000)
            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(sampleRate)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                        .build()
                )
                .setBufferSizeInBytes(bufferSize)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()

            track.play()
            audioTrack = track
            track
        } catch (t: Throwable) {
            Log.w("AudioAlertEngine", "AudioTrack stream unavailable: ${t.message}")
            null
        }
    }

    private fun playStereoBeep(azimuth: Float, hazard: HazardLevel) {
        val track = getOrCreateTrack() ?: return

        val (leftGain, rightGain) = SpatialGeometry.calculateStereoPan(azimuth)
        val frequency = if (hazard == HazardLevel.CRITICAL) 1760.0 else 880.0
        val numSamples = (sampleRate * durationMs) / 1000
        val buffer = ShortArray(numSamples * 2) // Interleaved Stereo: L, R, L, R...

        // Smooth 5ms linear attack/decay ramp to eliminate DC offset click
        val rampSamples = (sampleRate * 0.005).toInt().coerceAtLeast(1)

        for (i in 0 until numSamples) {
            val envelope = when {
                i < rampSamples -> i.toDouble() / rampSamples
                i > numSamples - rampSamples -> (numSamples - i).toDouble() / rampSamples
                else -> 1.0
            }

            val angle = 2.0 * Math.PI * i * frequency / sampleRate
            val sample = (sin(angle) * Short.MAX_VALUE * 0.7 * envelope).toInt()

            buffer[2 * i] = (sample * leftGain).toInt()
                .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            buffer[2 * i + 1] = (sample * rightGain).toInt()
                .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }

        try {
            track.write(buffer, 0, buffer.size, AudioTrack.WRITE_BLOCKING)
        } catch (t: Throwable) {
            Log.w("AudioAlertEngine", "AudioTrack write failed: ${t.message}")
        }
    }

    private fun releaseTrack() {
        try {
            audioTrack?.pause()
            audioTrack?.flush()
            audioTrack?.stop()
            audioTrack?.release()
        } catch (_: Throwable) {
        } finally {
            audioTrack = null
        }
    }
}
