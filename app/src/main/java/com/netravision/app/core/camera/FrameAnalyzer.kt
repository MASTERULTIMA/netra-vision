package com.netravision.app.core.camera

import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.netravision.app.data.model.ObstacleState
import com.netravision.app.domain.detector.IObjectDetector

class FrameAnalyzer(
    private val detector: IObjectDetector,
    private val onStateProduced: (ObstacleState) -> Unit
) : ImageAnalysis.Analyzer {

    override fun analyze(imageProxy: ImageProxy) {
        try {
            val state = detector.processFrame(imageProxy)
            onStateProduced(state)
        } finally {
            imageProxy.close()
        }
    }
}
