package com.luminacam.app.ui.components

import android.content.Context
import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminacam.app.ai.DownloadProgress
import com.luminacam.app.ai.ModelDownloadManager
import com.luminacam.app.ai.ModelDownloadResult
import com.luminacam.app.ai.ModelInstallState
import com.luminacam.app.ai.NeuralModelManager
import com.luminacam.app.ai.NeuralModelSpec
import com.luminacam.app.ui.theme.AccentBlue
import com.luminacam.app.ui.theme.AccentBlueLight
import com.luminacam.app.ui.theme.CameraBlueDark
import com.luminacam.app.ui.theme.CameraSurface
import com.luminacam.app.ui.theme.TextPrimary
import com.luminacam.app.ui.theme.TextSecondary
import kotlinx.coroutines.launch
import androidx.core.content.ContextCompat
import android.Manifest

private const val PREFS_AI = "ai_prefs"
private const val KEY_AUTO_DOWNLOAD = "ai_auto_download"
private const val KEY_WIFI_ONLY = "ai_wifi_only"

/**
 * Painel real "IA e modelos" dentro das configurações avançadas.
 * Mostra estado real, runtime, versão, licença, progresso, cancelamento,
 * verificação SHA-256/runtime, exclusão e reinstalação de cada modelo.
 * Inclui controles de download automático sob demanda e preferência por Wi-Fi.
 */
@Composable
fun AiModelManagerSection(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var statuses by remember { mutableStateOf(NeuralModelManager.inspectModels(context)) }
    val activeProgress = remember { mutableStateMapOf<String, DownloadProgress>() }

    val prefs = remember { context.getSharedPreferences(PREFS_AI, Context.MODE_PRIVATE) }
    var autoDownload by remember { mutableStateOf(prefs.getBoolean(KEY_AUTO_DOWNLOAD, false)) }
    var wifiOnly by remember { mutableStateOf(prefs.getBoolean(KEY_WIFI_ONLY, true)) }

    fun refresh() {
        statuses = NeuralModelManager.inspectModels(context)
    }

    Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = modifier.fillMaxWidth()) {
        // Controles globais de download inteligente
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(CameraSurface)
                .padding(11.dp)
        ) {
            Text(
                text = "Downloads inteligentes",
                color = TextPrimary,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold
            )
            Text(
                text = "Quando ativado, o app baixa automaticamente modelos de IA necessários às funções que você usar.",
                color = TextSecondary,
                fontSize = 10.sp,
                modifier = Modifier.padding(bottom = 8.dp)
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Download automático sob demanda", color = TextPrimary, fontSize = 12.sp)
                    Text("Baixa modelos necessários sem intervenção manual", color = TextSecondary, fontSize = 9.sp)
                }
                Switch(
                    checked = autoDownload,
                    onCheckedChange = { autoDownload = it; prefs.edit().putBoolean(KEY_AUTO_DOWNLOAD, it).apply() },
                    colors = SwitchDefaults.colors(checkedThumbColor = AccentBlue, checkedTrackColor = AccentBlueLight)
                )
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth().padding(top = 8.dp)
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Somente por Wi-Fi", color = TextPrimary, fontSize = 12.sp)
                    Text("Evita downloads pesados em rede móvel", color = TextSecondary, fontSize = 9.sp)
                }
                Switch(
                    checked = wifiOnly,
                    onCheckedChange = { wifiOnly = it; prefs.edit().putBoolean(KEY_WIFI_ONLY, it).apply() },
                    colors = SwitchDefaults.colors(checkedThumbColor = AccentBlue, checkedTrackColor = AccentBlueLight)
                )
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = modifier.fillMaxWidth()) {
            statuses.forEach { st ->
                val spec = st.spec
                val progress = activeProgress[spec.id]
                val isDownloading = progress != null

                val badgeColor = when (st.installState) {
                    ModelInstallState.INSTALLED_READY -> Color(0xFF81C784)
                    ModelInstallState.CORRUPTED, ModelInstallState.INCOMPATIBLE -> Color(0xFFFF8A80)
                    ModelInstallState.UNAVAILABLE_UPSTREAM -> Color(0xFFB0BEC5)
                    ModelInstallState.NOT_INSTALLED -> AccentBlueLight
                }
                val badgeText = when {
                    isDownloading -> "Baixando..."
                    st.installState == ModelInstallState.INSTALLED_READY -> "Pronto"
                    st.installState == ModelInstallState.CORRUPTED -> "Corrompido"
                    st.installState == ModelInstallState.INCOMPATIBLE -> "Incompatível"
                    st.installState == ModelInstallState.UNAVAILABLE_UPSTREAM -> "Conversão necessária"
                    else -> "Não instalado"
                }

                Column(
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(CameraSurface)
                        .padding(11.dp)
                ) {
                    Row(
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(spec.displayName, color = TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                            Text(
                                text = "${spec.shortRole} • ${spec.runtime.label} • ${spec.approxSizeLabel}",
                                color = TextSecondary,
                                fontSize = 10.sp
                            )
                        }
                        Text(badgeText, color = badgeColor, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
                    }

                    Text(
                        text = "${spec.versionLabel} • ${spec.license} • CPU-first (ARM64)",
                        color = TextSecondary.copy(alpha = 0.85f),
                        fontSize = 9.sp
                    )

                    if (progress != null) {
                        if (progress.fraction >= 0f) {
                            LinearProgressIndicator(
                                progress = { progress.fraction },
                                color = AccentBlue,
                                trackColor = CameraBlueDark,
                                modifier = Modifier.fillMaxWidth().height(4.dp).clip(CircleShape)
                            )
                            Text(
                                text = "${(progress.fraction * 100).toInt()}% (${formatMb(progress.bytesDownloaded)} / ${formatMb(progress.totalBytes)})",
                                color = AccentBlueLight,
                                fontSize = 9.sp
                            )
                        } else {
                            LinearProgressIndicator(
                                color = AccentBlue,
                                trackColor = CameraBlueDark,
                                modifier = Modifier.fillMaxWidth().height(4.dp).clip(CircleShape)
                            )
                            Text(
                                text = "${formatMb(progress.bytesDownloaded)} baixados",
                                color = AccentBlueLight,
                                fontSize = 9.sp
                            )
                        }
                    } else if (st.installState == ModelInstallState.UNAVAILABLE_UPSTREAM) {
                        Text(
                            text = spec.availabilityNote,
                            color = TextSecondary,
                            fontSize = 9.sp
                        )
                    }

                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.padding(top = 2.dp)
                    ) {
                        when {
                            isDownloading -> {
                                ModelPillButton("Cancelar", Color(0xFFFF8A80)) {
                                    ModelDownloadManager.cancel(spec)
                                }
                            }
                            st.installState == ModelInstallState.INSTALLED_READY -> {
                                ModelPillButton("Verificar", AccentBlueLight) {
                                    val res = NeuralModelManager.verifyModelIntegrity(context, spec)
                                    Toast.makeText(context, "${spec.displayName}: ${res.sourceLocation}", Toast.LENGTH_SHORT).show()
                                    refresh()
                                }
                                if (spec.downloadUrl != null) {
                                    ModelPillButton("Reinstalar", TextPrimary) {
                                        startDownload(context, spec, scope, activeProgress, autoDownload, wifiOnly) { refresh() }
                                    }
                                }
                                ModelPillButton("Excluir", Color(0xFFFF8A80)) {
                                    ModelDownloadManager.deleteInstalled(context, spec)
                                    Toast.makeText(context, "${spec.displayName} removido", Toast.LENGTH_SHORT).show()
                                    refresh()
                                }
                            }
                            spec.downloadUrl != null -> {
                                ModelPillButton(
                                    label = if (st.installState == ModelInstallState.CORRUPTED) "Reinstalar" else "Baixar",
                                    textColor = Color(0xFF061321),
                                    bg = AccentBlue
                                ) {
                                    startDownload(context, spec, scope, activeProgress, autoDownload, wifiOnly) { refresh() }
                                }
                            }
                            st.installState == ModelInstallState.UNAVAILABLE_UPSTREAM -> {
                                ModelPillButton("Sem fonte oficial", Color(0xFFB0BEC5), bg = Color(0xFFCFD8DC)) {
                                    Toast.makeText(context, spec.availabilityNote, Toast.LENGTH_LONG).show()
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

private fun startDownload(
    context: android.content.Context,
    spec: NeuralModelSpec,
    scope: kotlinx.coroutines.CoroutineScope,
    activeProgress: androidx.compose.runtime.snapshots.SnapshotStateMap<String, DownloadProgress>,
    autoDownload: Boolean,
    wifiOnly: Boolean,
    onDone: () -> Unit
) {
    activeProgress[spec.id] = DownloadProgress(spec.id, 0L, spec.expectedBytes ?: -1L, 0f)
    scope.launch {
        val result = ModelDownloadManager.downloadIfNeeded(
            context = context,
            spec = spec,
            onProgress = { p -> activeProgress[spec.id] = p },
            requireWifi = wifiOnly,
            autoAuthorized = autoDownload
        )
        activeProgress.remove(spec.id)
        when (result) {
            is ModelDownloadResult.Success ->
                Toast.makeText(context, "${spec.displayName} instalado e verificado", Toast.LENGTH_SHORT).show()
            is ModelDownloadResult.Cancelled ->
                Toast.makeText(context, "Download cancelado", Toast.LENGTH_SHORT).show()
            is ModelDownloadResult.WifiRequired ->
                Toast.makeText(context, "Wi-Fi necessário para baixar ${spec.displayName}", Toast.LENGTH_LONG).show()
            is ModelDownloadResult.Failed ->
                Toast.makeText(context, "Falha: ${result.reason}", Toast.LENGTH_LONG).show()
        }
        onDone()
    }
}

@Composable
private fun ModelPillButton(
    label: String,
    textColor: Color,
    bg: Color = CameraBlueDark,
    onClick: () -> Unit
) {
    Text(
        text = label,
        color = textColor,
        fontSize = 10.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier
            .clip(CircleShape)
            .background(bg)
            .clickable(onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 5.dp)
    )
}

private fun formatMb(bytes: Long): String {
    if (bytes <= 0L) return "0 MB"
    return String.format("%.1f MB", bytes.toFloat() / (1024f * 1024f))
}


