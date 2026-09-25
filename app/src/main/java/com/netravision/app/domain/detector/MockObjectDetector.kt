package com.netravision.app.domain.detector

import androidx.camera.core.ImageProxy
import com.netravision.app.data.model.BoundingBox
import com.netravision.app.data.model.HazardLevel
import com.netravision.app.data.model.ObstacleState
import com.netravision.app.domain.geometry.SpatialGeometry
import kotlin.math.sin

/**
 * Synthetic mock detector used for Phase 1 baseline verification.
 * Simulates an obstacle oscillating smoothly horizontally and moving back and forth in distance.
 */
class MockObjectDetector : IObjectDetector {

    private var frameCounter: Long = 0

    override fun processFrame(imageProxy: ImageProxy?): ObstacleState {
        frameCounter++

        // Oscillate normalized center X between 0.20 and 0.80
        val progress = frameCounter * 0.05
        val normCenterX = 0.5f + (sin(progress) * 0.3f).toFloat()

        // Distance oscillates between 1.0m and 3.5m
        val distance = 2.25f + (sin(progress * 0.5) * 1.25f).toFloat()

        val boxWidth = 0.25f
        val boxHeight = 0.40f
        val left = (normCenterX - boxWidth / 2f).coerceIn(0.0f, 1.0f - boxWidth)
        val right = left + boxWidth
        val top = 0.30f
        val bottom = top + boxHeight

        val azimuth = SpatialGeometry.calculateAzimuthDegrees(normCenterX)
        val hazardLevel = SpatialGeometry.classifyHazardLevel(distance)

        val label = when (hazardLevel) {
            HazardLevel.CRITICAL -> "Rintangan Kritis (Dekat)"
            HazardLevel.WARNING -> "Rintangan Terdeteksi"
            HazardLevel.CLEAR -> "Jalur Bersih"
        }

        return ObstacleState(
            isDetected = true,
            label = label,
            azimuthDegrees = azimuth,
            distanceMeters = distance,
            hazardLevel = hazardLevel,
            boundingBox = BoundingBox(
                left = left,
                top = top,
                right = right,
                bottom = bottom,
                label = label,
                confidence = 0.95f
            ),
            timestamp = System.currentTimeMillis()
        )
    }

    fun reset() {
        frameCounter = 0
    }
}
