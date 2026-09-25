package com.netravision.app.domain.detector

import androidx.camera.core.ImageProxy
import com.netravision.app.data.model.ObstacleState

interface IObjectDetector {
    fun processFrame(imageProxy: ImageProxy?): ObstacleState
}
