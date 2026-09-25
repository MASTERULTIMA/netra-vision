package com.netravision.app

import com.google.common.truth.Truth.assertThat
import com.netravision.app.data.model.HazardLevel
import com.netravision.app.domain.geometry.SpatialGeometry
import org.junit.Test

class SpatialGeometryTest {

    @Test
    fun calculateAzimuth_centerReturnsZeroDegrees() {
        val azimuth = SpatialGeometry.calculateAzimuthDegrees(0.5f, 68f)
        assertThat(azimuth).isWithin(0.01f).of(0.0f)
    }

    @Test
    fun calculateAzimuth_farLeftReturnsNegativeAngle() {
        val azimuth = SpatialGeometry.calculateAzimuthDegrees(0.0f, 68f)
        assertThat(azimuth).isWithin(0.01f).of(-34.0f)
    }

    @Test
    fun calculateAzimuth_farRightReturnsPositiveAngle() {
        val azimuth = SpatialGeometry.calculateAzimuthDegrees(1.0f, 68f)
        assertThat(azimuth).isWithin(0.01f).of(34.0f)
    }

    @Test
    fun classifyHazardLevel_scalesWithDistanceThresholds() {
        assertThat(SpatialGeometry.classifyHazardLevel(1.0f)).isEqualTo(HazardLevel.CRITICAL)
        assertThat(SpatialGeometry.classifyHazardLevel(1.5f)).isEqualTo(HazardLevel.CRITICAL)
        assertThat(SpatialGeometry.classifyHazardLevel(1.8f)).isEqualTo(HazardLevel.WARNING)
        assertThat(SpatialGeometry.classifyHazardLevel(2.5f)).isEqualTo(HazardLevel.WARNING)
        assertThat(SpatialGeometry.classifyHazardLevel(3.0f)).isEqualTo(HazardLevel.CLEAR)
    }

    @Test
    fun calculateStereoPan_leftSideFavorsLeftEar() {
        val (leftVolume, rightVolume) = SpatialGeometry.calculateStereoPan(-30.0f)
        assertThat(leftVolume).isGreaterThan(rightVolume)
        assertThat(leftVolume).isAtLeast(0.8f)
    }

    @Test
    fun calculateStereoPan_rightSideFavorsRightEar() {
        val (leftVolume, rightVolume) = SpatialGeometry.calculateStereoPan(30.0f)
        assertThat(rightVolume).isGreaterThan(leftVolume)
        assertThat(rightVolume).isAtLeast(0.8f)
    }

    @Test
    fun calculateStereoPan_centerYieldsBalancedEars() {
        val (leftVolume, rightVolume) = SpatialGeometry.calculateStereoPan(0.0f)
        assertThat(leftVolume).isWithin(0.01f).of(1.0f)
        assertThat(rightVolume).isWithin(0.01f).of(1.0f)
    }

    @Test
    fun calculateBeepInterval_decreasesAsObstacleApproaches() {
        val farInterval = SpatialGeometry.calculateBeepIntervalMs(3.5f)
        val midInterval = SpatialGeometry.calculateBeepIntervalMs(2.2f)
        val closeInterval = SpatialGeometry.calculateBeepIntervalMs(1.0f)

        assertThat(farInterval).isGreaterThan(midInterval)
        assertThat(midInterval).isGreaterThan(closeInterval)
        assertThat(closeInterval).isEqualTo(180L)
    }
}
