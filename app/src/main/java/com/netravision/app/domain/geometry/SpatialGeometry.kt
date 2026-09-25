package com.netravision.app.domain.geometry

import com.netravision.app.data.model.HazardLevel
import kotlin.math.max
import kotlin.math.min

object SpatialGeometry {

    private const val DEFAULT_FOV_DEGREES = 68.0f
    private const val CRITICAL_DISTANCE_THRESHOLD = 1.5f
    private const val WARNING_DISTANCE_THRESHOLD = 2.5f

    /**
     * Calculates azimuth angle relative to the optical center.
     * Normalized center X is in range [0.0, 1.0].
     * Returns angle in degrees in [-FOV/2, +FOV/2] (negative = left, positive = right).
     */
    fun calculateAzimuthDegrees(
        normalizedCenterX: Float,
        horizontalFovDegrees: Float = DEFAULT_FOV_DEGREES
    ): Float {
        val clampedX = max(0.0f, min(1.0f, normalizedCenterX))
        return (clampedX - 0.5f) * horizontalFovDegrees
    }

    /**
     * Categorizes proximity into hazard levels based on estimated distance.
     */
    fun classifyHazardLevel(distanceMeters: Float): HazardLevel {
        return when {
            distanceMeters <= CRITICAL_DISTANCE_THRESHOLD -> HazardLevel.CRITICAL
            distanceMeters <= WARNING_DISTANCE_THRESHOLD -> HazardLevel.WARNING
            else -> HazardLevel.CLEAR
        }
    }

    /**
     * Calculates stereo audio volumes (leftVolume, rightVolume) based on azimuth.
     * Azimuth in range [-45, +45].
     * Returns Pair(leftVolume, rightVolume) each in range [0.1f, 1.0f].
     */
    fun calculateStereoPan(azimuthDegrees: Float): Pair<Float, Float> {
        val normalized = max(-45.0f, min(45.0f, azimuthDegrees)) / 45.0f // -1.0 (full left) to +1.0 (full right)
        val left = max(0.15f, min(1.0f, 1.0f - max(0.0f, normalized) * 0.85f))
        val right = max(0.15f, min(1.0f, 1.0f - max(0.0f, -normalized) * 0.85f))
        return Pair(left, right)
    }

    /**
     * Determines repetition interval for audio pulses based on distance.
     * Returns interval in milliseconds.
     */
    fun calculateBeepIntervalMs(distanceMeters: Float): Long {
        return when {
            distanceMeters <= 1.2f -> 180L
            distanceMeters <= 2.0f -> 450L
            distanceMeters <= 3.0f -> 900L
            else -> 1500L
        }
    }
}
