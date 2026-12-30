package com.luminacam.app.ui

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowBack
import androidx.compose.material.icons.rounded.UploadFile
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminacam.app.camera.SensorCapabilities
import com.luminacam.app.processing.AdvancedCompPhotoConfig
import com.luminacam.app.processing.LibPatcherConfig
import com.luminacam.app.processing.ProcessingXmlProfile
import com.luminacam.app.processing.XmlProfileManager
import com.luminacam.app.ui.components.AiModelManagerSection
import com.luminacam.app.ui.theme.AccentBlue
import com.luminacam.app.ui.theme.CameraSurface
import com.luminacam.app.ui.theme.CameraSurfaceElevated
import com.luminacam.app.ui.theme.TextPrimary
import com.luminacam.app.ui.theme.TextSecondary
import kotlin.math.roundToInt

@Composable
fun CameraSettingsScreen(
    context: Context,
    config: AdvancedCompPhotoConfig,
    libPatcher: LibPatcherConfig,
    sensorCaps: SensorCapabilities?,
    xmlProfiles: List<ProcessingXmlProfile>,
    aspectRatioLabel: String = "3:4",
    showGrid: Boolean = true,
    onToggleGrid: (Boolean) -> Unit = {},
    smartAntiBlurEnabled: Boolean = false,
    onToggleSmartAntiBlur: (Boolean) -> Unit = {},
    exposureCompNormalized: Float = 0f,
    onExposureCompChange: (Float) -> Unit = {},
    manualExposureEnabled: Boolean = false,
    onToggleManualExposure: (Boolean) -> Unit = {},
    manualIso: Int = 400,
    onManualIsoChange: (Int) -> Unit = {},
    manualShutterMs: Float = 16f,
    onManualShutterChange: (Float) -> Unit = {},
    onUpdateConfig: (AdvancedCompPhotoConfig) -> Unit,
    onUpdateLibPatcher: (LibPatcherConfig) -> Unit,
    onApplyXmlProfile: (ProcessingXmlProfile) -> Unit,
    onRefreshXmlProfiles: (List<ProcessingXmlProfile>) -> Unit,
    onDismiss: () -> Unit
) {
    val activeXml = remember(xmlProfiles) { xmlProfiles.firstOrNull { !it.isDefault } }

    val isoMin = (sensorCaps?.isoRange?.lower ?: 100).coerceAtLeast(50).toFloat()
    val isoMax = (sensorCaps?.isoRange?.upper ?: 3200).coerceAtLeast(isoMin.toInt() + 100).toFloat()
    val shutterMinMs = ((sensorCaps?.exposureTimeRangeNs?.lower ?: 1_000_000L) / 1_000_000f).coerceAtLeast(0.5f)
    val shutterMaxMs = ((sensorCaps?.exposureTimeRangeNs?.upper ?: 500_000_000L) / 1_000_000f).coerceIn(10f, 1000f)

    val importLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            val fileName = runCatching {
                context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) c.getString(0) else null
                }
            }.getOrNull()
            val xmlText = runCatching {
                context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
            }.getOrNull()
            val parsed = xmlText?.let { XmlProfileManager.parseAndValidateXml(it).getOrNull() }
            if (parsed != null) {
                val displayName = fileName?.removeSuffix(".xml")?.takeIf { it.isNotBlank() } ?: parsed.name
                val imported = parsed.copy(name = displayName, isDefault = false)
                XmlProfileManager.saveProfile(context, imported)
                onRefreshXmlProfiles(XmlProfileManager.listProfiles(context))
                onApplyXmlProfile(imported)
                Toast.makeText(context, "Perfil '${imported.name}' ativado", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(context, "Arquivo XML inválido", Toast.LENGTH_SHORT).show()
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CameraSurface)
            .statusBarsPadding()
            .navigationBarsPadding()
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(
                onClick = onDismiss,
                modifier = Modifier
                    .size(44.dp)
                    .clip(CircleShape)
            ) {
                Icon(
                    imageVector = Icons.Rounded.ArrowBack,
                    contentDescription = "Voltar",
                    tint = TextPrimary
                )
            }
            Spacer(modifier = Modifier.width(4.dp))
            Text(
                text = "Configurações",
                color = TextPrimary,
                fontSize = 22.sp,
                fontWeight = FontWeight.Medium
            )
        }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp)
        ) {
            // CAPTURA
            SectionLabel("Captura")
            SettingsGroup {
                SwitchItem(
                    title = "Captura inteligente",
                    subtitle = "3 fotos, salva a mais nítida",
                    checked = smartAntiBlurEnabled,
                    onCheckedChange = onToggleSmartAntiBlur
                )
                GroupDivider()
                SwitchItem(
                    title = "Grade",
                    checked = showGrid,
                    onCheckedChange = onToggleGrid
                )
                GroupDivider()
                ValueItem(
                    title = "Proporção",
                    value = aspectRatioLabel
                )
            }

            Spacer(modifier = Modifier.height(20.dp))

            // EXPOSIÇÃO MANUAL (EV, ISO, OBTURADOR)
            SectionLabel("Exposição")
            SettingsGroup {
                val evDisplay = exposureCompNormalized * 2.0f
                SliderItem(
                    title = "Exposição (EV)",
                    valueLabel = String.format("%+.1f EV", evDisplay),
                    value = exposureCompNormalized,
                    valueRange = -1f..1f,
                    onValueChange = onExposureCompChange
                )
                GroupDivider()
                SwitchItem(
                    title = "Modo manual",
                    subtitle = "ISO e obturador",
                    checked = manualExposureEnabled,
                    onCheckedChange = onToggleManualExposure
                )
                AnimatedVisibility(visible = manualExposureEnabled) {
                    Column {
                        GroupDivider()
                        SliderItem(
                            title = "ISO",
                            valueLabel = manualIso.toString(),
                            value = manualIso.toFloat().coerceIn(isoMin, isoMax),
                            valueRange = isoMin..isoMax,
                            onValueChange = { onManualIsoChange(it.roundToInt()) }
                        )
                        GroupDivider()
                        SliderItem(
                            title = "Obturador",
                            valueLabel = String.format("%.1f ms", manualShutterMs),
                            value = manualShutterMs.coerceIn(shutterMinMs, shutterMaxMs),
                            valueRange = shutterMinMs..shutterMaxMs,
                            onValueChange = onManualShutterChange
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(20.dp))

            // PROCESSAMENTO E IMAGEM
            SectionLabel("Imagem")
            SettingsGroup {
                SwitchItem(
                    title = "Super-resolução",
                    checked = config.aiSuperResEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(aiSuperResEnabled = it)) }
                )
                AnimatedVisibility(visible = config.aiSuperResEnabled) {
                    Column {
                        GroupDivider()
                        SliderItem(
                            title = "Resolução extra",
                            valueLabel = String.format("%.1fx", config.extraResolutionMultiplier),
                            value = config.extraResolutionMultiplier.coerceIn(1.0f, 4.0f),
                            valueRange = 1.0f..4.0f,
                            steps = 5,
                            onValueChange = {
                                val snapped = ((it * 2f).roundToInt() / 2f).coerceIn(1.0f, 4.0f)
                                onUpdateConfig(config.copy(extraResolutionMultiplier = snapped))
                            }
                        )
                    }
                }
                GroupDivider()
                SwitchItem(
                    title = "Redução de ruído",
                    checked = config.aiDenoisingEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(aiDenoisingEnabled = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Pouca luz",
                    checked = config.aiLowLightEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(aiLowLightEnabled = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Nitidez adaptativa",
                    checked = config.adaptiveSharpeningEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(adaptiveSharpeningEnabled = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Correção de lente",
                    checked = config.lensCorrectionEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(lensCorrectionEnabled = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Fusão multi-quadro",
                    checked = config.burstFusionEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(burstFusionEnabled = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Reconhecimento de cena",
                    checked = config.aiSceneRecognitionEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(aiSceneRecognitionEnabled = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Segmentação de retrato",
                    checked = config.aiPortraitSegEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(aiPortraitSegEnabled = it)) }
                )
                AnimatedVisibility(visible = config.aiPortraitSegEnabled) {
                    Column {
                        GroupDivider()
                        SliderItem(
                            title = "Desfoque de fundo",
                            valueLabel = "${(config.portraitBlurStrength * 100f).roundToInt()}%",
                            value = config.portraitBlurStrength.coerceIn(0f, 1f),
                            valueRange = 0f..1f,
                            onValueChange = { onUpdateConfig(config.copy(portraitBlurStrength = it)) }
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(20.dp))

            // VISOR
            SectionLabel("Visor")
            SettingsGroup {
                SwitchItem(
                    title = "Assistente de enquadramento",
                    checked = config.compositionAssistantEnabled,
                    onCheckedChange = { onUpdateConfig(config.copy(compositionAssistantEnabled = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Focus peaking",
                    checked = config.showFocusPeaking,
                    onCheckedChange = { onUpdateConfig(config.copy(showFocusPeaking = it)) }
                )
                GroupDivider()
                SwitchItem(
                    title = "Zebra",
                    checked = config.showZebraClipping,
                    onCheckedChange = { onUpdateConfig(config.copy(showZebraClipping = it)) }
                )
            }

            Spacer(modifier = Modifier.height(20.dp))

            // PERFIL XML
            SectionLabel("Perfil XML")
            SettingsGroup {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 18.dp, vertical = 14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = activeXml?.name ?: "Nenhum perfil ativo",
                            color = TextPrimary,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        if (activeXml != null) {
                            Text(
                                text = "Ativo",
                                color = TextSecondary,
                                fontSize = 12.sp
                            )
                        }
                    }
                    Spacer(modifier = Modifier.width(12.dp))
                    FilledTonalButton(
                        onClick = { importLauncher.launch(arrayOf("text/xml", "application/xml", "*/*")) },
                        shape = RoundedCornerShape(18.dp),
                        colors = ButtonDefaults.filledTonalButtonColors(
                            containerColor = AccentBlue.copy(alpha = 0.18f),
                            contentColor = AccentBlue
                        )
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.UploadFile,
                            contentDescription = null,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Importar", fontSize = 13.sp, fontWeight = FontWeight.Medium)
                    }
                }
            }

            Spacer(modifier = Modifier.height(20.dp))

            // MODELOS DE IA COM DOWNLOADS REAIS
            SectionLabel("Modelos de IA")
            SettingsGroup {
                Column(modifier = Modifier.padding(12.dp)) {
                    AiModelManagerSection()
                }
            }

            Spacer(modifier = Modifier.height(20.dp))

            // SISTEMA
            SectionLabel("Sistema")
            SettingsGroup {
                ValueItem(
                    title = "Estabilização",
                    value = if (sensorCaps?.supportsOis == true) "Ótica" else "Eletrônica"
                )
                GroupDivider()
                ValueItem(
                    title = "Qualidade JPEG",
                    value = "95%"
                )
            }

            Spacer(modifier = Modifier.height(28.dp))
        }
    }
}

@Composable
private fun SectionLabel(text: String) {
    Text(
        text = text,
        color = AccentBlue,
        fontSize = 13.sp,
        fontWeight = FontWeight.Medium,
        modifier = Modifier.padding(start = 12.dp, bottom = 8.dp)
    )
}

@Composable
private fun SettingsGroup(content: @Composable () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(24.dp))
            .background(CameraSurfaceElevated)
    ) {
        content()
    }
}

@Composable
private fun GroupDivider() {
    HorizontalDivider(
        modifier = Modifier.padding(horizontal = 18.dp),
        thickness = 1.dp,
        color = Color.White.copy(alpha = 0.06f)
    )
}

@Composable
private fun ValueItem(
    title: String,
    value: String
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 18.dp, vertical = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = title,
            color = TextPrimary,
            fontSize = 15.sp,
            fontWeight = FontWeight.Normal
        )
        Text(
            text = value,
            color = TextSecondary,
            fontSize = 14.sp
        )
    }
}

@Composable
private fun SwitchItem(
    title: String,
    subtitle: String? = null,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onCheckedChange(!checked) }
            .padding(horizontal = 18.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                color = TextPrimary,
                fontSize = 15.sp,
                fontWeight = FontWeight.Normal
            )
            if (!subtitle.isNullOrBlank()) {
                Spacer(modifier = Modifier.height(2.dp))
                Text(
                    text = subtitle,
                    color = TextSecondary,
                    fontSize = 12.sp
                )
            }
        }
        Spacer(modifier = Modifier.width(12.dp))
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color(0xFF061321),
                checkedTrackColor = AccentBlue,
                uncheckedTrackColor = Color.White.copy(alpha = 0.12f),
                uncheckedThumbColor = TextSecondary
            )
        )
    }
}

@Composable
private fun SliderItem(
    title: String,
    valueLabel: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    steps: Int = 0,
    onValueChange: (Float) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 18.dp, vertical = 10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = title,
                color = TextPrimary,
                fontSize = 15.sp,
                fontWeight = FontWeight.Normal
            )
            Text(
                text = valueLabel,
                color = AccentBlue,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium
            )
        }
        Slider(
            value = value.coerceIn(valueRange.start, valueRange.endInclusive),
            onValueChange = onValueChange,
            valueRange = valueRange,
            steps = steps,
            colors = SliderDefaults.colors(
                thumbColor = AccentBlue,
                activeTrackColor = AccentBlue,
                inactiveTrackColor = Color.White.copy(alpha = 0.14f)
            )
        )
    }
}
