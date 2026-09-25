package com.netravision.app

import com.google.common.truth.Truth.assertThat
import com.netravision.app.domain.detector.MockObjectDetector
import org.junit.Test

class MockObjectDetectorTest {

    @Test
    fun processFrame_generatesValidObstacleState() {
        val detector = MockObjectDetector()
        val state = detector.processFrame(null)

        assertThat(state.isDetected).isTrue()
        assertThat(state.distanceMeters).isAtLeast(1.0f)
        assertThat(state.distanceMeters).isAtMost(4.0f)
        assertThat(state.azimuthDegrees).isAtLeast(-45.0f)
        assertThat(state.azimuthDegrees).isAtMost(45.0f)

        val box = state.boundingBox
        assertThat(box).isNotNull()
        assertThat(box!!.left).isAtLeast(0.0f)
        assertThat(box.right).isAtMost(1.0f)
        assertThat(box.width).isGreaterThan(0.0f)
        assertThat(box.height).isGreaterThan(0.0f)
    }

    @Test
    fun processFrame_consecutiveFramesOscillateContinuously() {
        val detector = MockObjectDetector()
        val state1 = detector.processFrame(null)
        val state2 = detector.processFrame(null)

        assertThat(state1.timestamp).isAtMost(state2.timestamp)
        // Ensure state updates across ticks
        assertThat(state1.boundingBox?.left).isNotEqualTo(state2.boundingBox?.left)
    }
}
