package com.netravision.app

import com.google.common.truth.Truth.assertThat
import com.netravision.app.data.model.HazardLevel
import com.netravision.app.data.model.ObstacleState
import com.netravision.app.domain.detector.MockObjectDetector
import com.netravision.app.presentation.MainViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Before
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class MainViewModelTest {

    private val testDispatcher = StandardTestDispatcher()

    @Before
    fun setUp() {
        Dispatchers.setMain(testDispatcher)
    }

    @After
    fun tearDown() {
        Dispatchers.resetMain()
    }

    @Test
    fun onObstacleDetected_updatesObstacleStateFlow() {
        val viewModel = MainViewModel(MockObjectDetector())
        val testState = ObstacleState(
            isDetected = true,
            label = "Rintangan Uji",
            azimuthDegrees = -15f,
            distanceMeters = 1.2f,
            hazardLevel = HazardLevel.CRITICAL
        )

        viewModel.onObstacleDetected(testState)

        assertThat(viewModel.obstacleState.value).isEqualTo(testState)
    }
}
