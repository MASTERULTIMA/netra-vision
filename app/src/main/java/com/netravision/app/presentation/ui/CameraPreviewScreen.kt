package com.netravision.app.presentation.ui

import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.viewinterop.AndroidView
import com.netravision.app.core.camera.CameraManager
import com.netravision.app.core.camera.FrameAnalyzer
import com.netravision.app.presentation.MainViewModel

@Composable
fun CameraPreviewScreen(
    viewModel: MainViewModel,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val obstacleState by viewModel.obstacleState.collectAsState()

    val cameraManager = remember { CameraManager(context) }
    val frameAnalyzer = remember {
        FrameAnalyzer(viewModel.detector) { state ->
            viewModel.onObstacleDetected(state)
        }
    }

    DisposableEffect(lifecycleOwner) {
        onDispose {
            cameraManager.shutdown()
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        // CameraX live PreviewView
        AndroidView(
            factory = { ctx ->
                PreviewView(ctx).apply {
                    cameraManager.startCamera(
                        lifecycleOwner = lifecycleOwner,
                        previewView = this,
                        analyzer = frameAnalyzer,
                        onError = { error ->
                            error.printStackTrace()
                        }
                    )
                }
            },
            modifier = Modifier.fillMaxSize()
        )

        // Accessible High-Contrast HUD Overlay
        AccessibleDebugOverlay(
            state = obstacleState,
            modifier = Modifier.fillMaxSize()
        )
    }
}
