package com.netravision.app.presentation

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.netravision.app.core.audio.AudioAlertEngine
import com.netravision.app.data.model.ObstacleState
import com.netravision.app.domain.detector.IObjectDetector
import com.netravision.app.domain.detector.MockObjectDetector
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

class MainViewModel(
    val detector: IObjectDetector = MockObjectDetector()
) : ViewModel() {

    private val _obstacleState = MutableStateFlow(ObstacleState())
    val obstacleState: StateFlow<ObstacleState> = _obstacleState.asStateFlow()

    private val audioEngine = AudioAlertEngine(viewModelScope)

    init {
        audioEngine.start()
    }

    fun onObstacleDetected(state: ObstacleState) {
        _obstacleState.value = state
        audioEngine.updateObstacle(
            azimuth = state.azimuthDegrees,
            distance = state.distanceMeters,
            hazard = state.hazardLevel
        )
    }

    override fun onCleared() {
        super.onCleared()
        audioEngine.stop()
    }
}
