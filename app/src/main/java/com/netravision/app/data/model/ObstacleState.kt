package com.netravision.app.data.model

enum class HazardLevel {
    CLEAR,
    WARNING,
    CRITICAL
}

data class ObstacleState(
    val isDetected: Boolean = false,
    val label: String = "Jalur Bersih",
    val azimuthDegrees: Float = 0f, // Negative: Left, Positive: Right (-45° to +45°)
    val distanceMeters: Float = 3.5f,
    val hazardLevel: HazardLevel = HazardLevel.CLEAR,
    val boundingBox: BoundingBox? = null,
    val timestamp: Long = System.currentTimeMillis()
)
