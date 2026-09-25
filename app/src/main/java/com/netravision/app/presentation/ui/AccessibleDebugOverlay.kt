package com.netravision.app.presentation.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.netravision.app.data.model.HazardLevel
import com.netravision.app.data.model.ObstacleState

@Composable
fun AccessibleDebugOverlay(
    state: ObstacleState,
    modifier: Modifier = Modifier
) {
    val hazardColor = when (state.hazardLevel) {
        HazardLevel.CRITICAL -> Color(0xFFFF1744)
        HazardLevel.WARNING -> Color(0xFFFFD600)
        HazardLevel.CLEAR -> Color(0xFF00E676)
    }

    val bannerTextColor = when (state.hazardLevel) {
        HazardLevel.WARNING -> Color.Black
        else -> Color.White
    }

    val a11yDescription = "${state.label}. Jarak ${String.format("%.1f", state.distanceMeters)} meter. Arah ${String.format("%.0f", state.azimuthDegrees)} derajat."

    Box(
        modifier = modifier
            .fillMaxSize()
            .semantics { contentDescription = a11yDescription }
    ) {
        // Draw synthetic bounding box on screen
        Canvas(modifier = Modifier.fillMaxSize()) {
            val box = state.boundingBox
            if (box != null && state.hazardLevel != HazardLevel.CLEAR) {
                val leftPx = box.left * size.width
                val topPx = box.top * size.height
                val widthPx = box.width * size.width
                val heightPx = box.height * size.height

                drawRect(
                    color = hazardColor,
                    topLeft = Offset(leftPx, topPx),
                    size = Size(widthPx, heightPx),
                    style = Stroke(width = 6.dp.toPx())
                )
            }
        }

        // Top Status HUD Banner (High Contrast)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp)
                .background(Color(0xCC000000), shape = RoundedCornerShape(12.dp))
                .padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(hazardColor, shape = RoundedCornerShape(8.dp))
                    .padding(vertical = 8.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = state.label.uppercase(),
                    color = bannerTextColor,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Bold
                )
            }

            Spacer(modifier = Modifier.height(12.dp))

            Text(
                text = "JARAK: ${String.format("%.2f", state.distanceMeters)} m | AZIMUTH: ${String.format("%+.1f°", state.azimuthDegrees)}",
                color = Color.White,
                fontSize = 16.sp,
                fontWeight = FontWeight.SemiBold
            )

            Spacer(modifier = Modifier.height(4.dp))

            val audioSide = when {
                state.azimuthDegrees < -8f -> "STEREO KIRI"
                state.azimuthDegrees > 8f -> "STEREO KANAN"
                else -> "STEREO TENGAH"
            }

            Text(
                text = "PANDUAN AUDIO: $audioSide",
                color = Color(0xFF81D4FA),
                fontSize = 14.sp,
                fontWeight = FontWeight.Medium
            )
        }
    }
}
