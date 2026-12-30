package com.luminacam.app.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Rect
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest
import kotlin.math.min
import kotlin.math.roundToInt

enum class NeuralRuntime(val label: String) {
    LITERT("LiteRT"),
    ONNX_RUNTIME("ONNX Runtime")
}

enum class ModelInstallState {
    NOT_INSTALLED,
    INSTALLED_READY,
    CORRUPTED,
    INCOMPATIBLE,
    UNAVAILABLE_UPSTREAM
}

/**
 * Especificação dos modelos neurais com artefatos de download configurados no LuminaCam.
 * Somente URLs HTTPS verificadas em fontes oficiais/upstream são incluídas.
 * Modelos sem artefato ONNX móvel verificado ficam com downloadUrl = null (nunca URLs inventadas).
 */
enum class NeuralModelSpec(
    val id: String,
    val displayName: String,
    val shortRole: String,
    val fileName: String,
    val runtime: NeuralRuntime,
    val license: String,
    val versionLabel: String,
    val approxSizeLabel: String,
    val defaultTileSize: Int,
    val tileOverlap: Int,
    val downloadUrl: String?,
    val expectedBytes: Long?,
    val expectedSha256: String?,
    val upstreamPage: String,
    val userToggleable: Boolean = true,
    val availabilityNote: String = ""
) {
    MOBILENET_V4(
        id = "mobilenet_v4",
        displayName = "MobileNetV4 Conv Medium",
        shortRole = "Reconhecimento de cenas",
        fileName = "mobilenet_v4.tflite",
        runtime = NeuralRuntime.LITERT,
        license = "Apache-2.0 (timm / MobileNetV4)",
        versionLabel = "256x256 FP32",
        approxSizeLabel = "~39 MB",
        defaultTileSize = 256,
        tileOverlap = 0,
        downloadUrl = "https://huggingface.co/byoussef/MobileNetV4_Conv_Medium_TFLite_256/resolve/main/mobilenetv4_conv_medium.e500_r256_in1k_float32.tflite",
        expectedBytes = null,
        expectedSha256 = null,
        upstreamPage = "https://huggingface.co/byoussef/MobileNetV4_Conv_Medium_TFLite_256"
    ),
    SELFIE_MULTICLASS(
        id = "selfie_multiclass_256x256",
        displayName = "MediaPipe Selfie Multiclass",
        shortRole = "Segmentação (6 classes)",
        fileName = "selfie_multiclass_256x256.tflite",
        runtime = NeuralRuntime.LITERT,
        license = "Apache-2.0 (Google LLC)",
        versionLabel = "v1 FP32 (256x256)",
        approxSizeLabel = "16,4 MB",
        defaultTileSize = 256,
        tileOverlap = 0,
        downloadUrl = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        expectedBytes = 16_371_837L,
        expectedSha256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
        upstreamPage = "https://developers.google.com/mediapipe/solutions/vision/image_segmenter"
    ),
    REAL_ESRGAN_X4PLUS(
        id = "realesrgan_x4plus",
        displayName = "Real-ESRGAN-x4plus",
        shortRole = "Super-resolução 4x",
        fileName = "RealESRGAN_x4plus.onnx",
        runtime = NeuralRuntime.ONNX_RUNTIME,
        license = "BSD-3-Clause (xinntao)",
        versionLabel = "FP16 ONNX",
        approxSizeLabel = "33,6 MB",
        defaultTileSize = 192,
        tileOverlap = 16,
        downloadUrl = "https://huggingface.co/laichaoyi/MixupModels/resolve/ed7f4d1001bfc661fdfc98da7f089707070f0cdf/RealESRGAN_x4plus.fp16.onnx",
        expectedBytes = null,
        expectedSha256 = null,
        upstreamPage = "https://github.com/xinntao/Real-ESRGAN"
    ),

}

data class NeuralModelStatus(
    val spec: NeuralModelSpec,
    val isAvailableLocally: Boolean,
    val installState: ModelInstallState,
    val sourceLocation: String,
    val fileSizeBytes: Long = 0L,
    val sha256Verified: Boolean = false
)

data class MulticlassSegmentationMask(
    val width: Int,
    val height: Int,
    val classIds: ByteArray,
    val foregroundConfidence: FloatArray
)

/**
 * Gerenciador central de inferência neural local para os modelos distribuíveis.
 * - CPU-first (compatibilidade garantida com Motorola Moto G53 5G / Snapdragon 480+ / Android 14).
 * - Um único modelo pesado carregado por vez, liberado em finally.
 * - Zero inferências falsas: retorna null quando o peso não existe ou é incompatível.
 */
object NeuralModelManager {

    private const val MIN_FREE_RAM_BYTES = 180L * 1024L * 1024L
    private const val MAX_NEURAL_OUTPUT_DIM = 4096

    @Volatile
    private var env: OrtEnvironment? = null

    fun modelsDir(context: Context): File = File(context.filesDir, "models").apply { mkdirs() }

    fun modelFile(context: Context, spec: NeuralModelSpec): File = File(modelsDir(context), spec.fileName)

    fun inspectModels(context: Context): List<NeuralModelStatus> {
        return NeuralModelSpec.entries.filter { it.downloadUrl != null }.map { inspectSingle(context, it) }
    }

    fun inspectSingle(context: Context, spec: NeuralModelSpec): NeuralModelStatus {
        val privateFile = modelFile(context, spec)
        if (privateFile.exists()) {
            val size = privateFile.length()
            if (size < 1024L) {
                return NeuralModelStatus(spec, false, ModelInstallState.CORRUPTED, "Arquivo corrompido", size, false)
            }
            val shaOk = spec.expectedSha256 == null ||
                computeSha256(privateFile).equals(spec.expectedSha256, ignoreCase = true)
            return if (shaOk) {
                NeuralModelStatus(
                    spec = spec,
                    isAvailableLocally = true,
                    installState = ModelInstallState.INSTALLED_READY,
                    sourceLocation = "Instalado localmente",
                    fileSizeBytes = size,
                    sha256Verified = spec.expectedSha256 != null
                )
            } else {
                NeuralModelStatus(spec, false, ModelInstallState.CORRUPTED, "Hash SHA-256 inválido", size, false)
            }
        }
        if (hasAssetModel(context, spec.fileName)) {
            return NeuralModelStatus(spec, true, ModelInstallState.INSTALLED_READY, "Embutido (assets)", 0L, false)
        }
        return if (spec.downloadUrl == null) {
            NeuralModelStatus(spec, false, ModelInstallState.UNAVAILABLE_UPSTREAM, "Conversão ONNX necessária", 0L, false)
        } else {
            NeuralModelStatus(spec, false, ModelInstallState.NOT_INSTALLED, "Não instalado", 0L, false)
        }
    }

    /**
     * Verifica integridade real (tamanho, SHA-256 quando conhecido e abertura real no runtime).
     */
    fun verifyModelIntegrity(context: Context, spec: NeuralModelSpec): NeuralModelStatus {
        val status = inspectSingle(context, spec)
        if (!status.isAvailableLocally) return status
        val canOpen = when (spec.runtime) {
            NeuralRuntime.LITERT -> openLiteRtInterpreter(context, spec)?.also { runCatching { it.close() } } != null
            NeuralRuntime.ONNX_RUNTIME -> openOnnxSession(context, spec)?.also { runCatching { it.close() } } != null
        }
        return if (canOpen) {
            status.copy(installState = ModelInstallState.INSTALLED_READY, sourceLocation = "Verificado e pronto")
        } else {
            status.copy(isAvailableLocally = false, installState = ModelInstallState.INCOMPATIBLE, sourceLocation = "Incompatível com runtime")
        }
    }

    fun isModelAvailable(context: Context, spec: NeuralModelSpec): Boolean {
        val f = modelFile(context, spec)
        if (f.exists() && f.length() > 1024L) return true
        return hasAssetModel(context, spec.fileName)
    }

    fun hasEnoughMemoryForInference(): Boolean {
        val rt = Runtime.getRuntime()
        val used = rt.totalMemory() - rt.freeMemory()
        val remaining = rt.maxMemory() - used
        return remaining >= MIN_FREE_RAM_BYTES
    }

    fun computeSha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { fis ->
            val buf = ByteArray(16 * 1024)
            while (true) {
                val read = fis.read(buf)
                if (read <= 0) break
                digest.update(buf, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    /** IA 1 — MobileNetV4 (LiteRT, 256x256) */
    fun runMobileNetV4SceneIndex(context: Context, source: Bitmap): Pair<Int, Float>? {
        val spec = NeuralModelSpec.MOBILENET_V4
        if (!hasEnoughMemoryForInference() || !isModelAvailable(context, spec)) return null
        val interpreter = openLiteRtInterpreter(context, spec) ?: return null
        return try {
            val inShape = interpreter.getInputTensor(0).shape()
            val inH = inShape.getOrNull(1)?.takeIf { it > 0 } ?: spec.defaultTileSize
            val inW = inShape.getOrNull(2)?.takeIf { it > 0 } ?: spec.defaultTileSize
            val resized = Bitmap.createScaledBitmap(source, inW, inH, true)
            val inputBuffer = bitmapToRgbFloatBuffer(resized, normalizeNeg1To1 = false)
            if (resized !== source && !resized.isRecycled) resized.recycle()

            val outShape = interpreter.getOutputTensor(0).shape()
            val numClasses = outShape.lastOrNull()?.coerceAtLeast(2) ?: 1000
            val output = Array(1) { FloatArray(numClasses) }
            interpreter.run(inputBuffer, output)

            val scores = output[0]
            var bestIdx = 0
            var bestScore = Float.NEGATIVE_INFINITY
            for (i in scores.indices) {
                if (scores[i] > bestScore) {
                    bestScore = scores[i]
                    bestIdx = i
                }
            }
            bestIdx to bestScore.coerceIn(0f, 1f)
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { interpreter.close() }
        }
    }

    /** IA 2 — MediaPipe Selfie Multiclass Segmenter (LiteRT, 256x256, 6 classes) */
    fun runSelfieMulticlassSegmentation(context: Context, source: Bitmap): MulticlassSegmentationMask? {
        val spec = NeuralModelSpec.SELFIE_MULTICLASS
        if (!hasEnoughMemoryForInference() || !isModelAvailable(context, spec)) return null
        val interpreter = openLiteRtInterpreter(context, spec) ?: return null
        return try {
            val s = spec.defaultTileSize
            val resized = Bitmap.createScaledBitmap(source, s, s, true)
            val inputBuffer = bitmapToRgbFloatBuffer(resized, normalizeNeg1To1 = false)
            if (resized !== source && !resized.isRecycled) resized.recycle()

            val output = Array(1) { Array(s) { Array(s) { FloatArray(6) } } }
            interpreter.run(inputBuffer, output)

            val total = s * s
            val classIds = ByteArray(total)
            val fgConf = FloatArray(total)
            for (y in 0 until s) {
                val rowOff = y * s
                for (x in 0 until s) {
                    val probs = output[0][y][x]
                    var bestC = 0
                    var bestP = probs[0]
                    for (c in 1 until 6) {
                        if (probs[c] > bestP) {
                            bestP = probs[c]
                            bestC = c
                        }
                    }
                    classIds[rowOff + x] = bestC.toByte()
                    fgConf[rowOff + x] = (1f - probs[0]).coerceIn(0f, 1f)
                }
            }
            MulticlassSegmentationMask(width = s, height = s, classIds = classIds, foregroundConfidence = fgConf)
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { interpreter.close() }
        }
    }

    /** IA 3 — Real-ESRGAN-x4plus (ONNX Runtime Mobile, tiled 128x128 + overlap 12) */
    fun runRealEsrganX4PlusTiled(
        context: Context,
        source: Bitmap,
        onProgress: (Float) -> Unit = {}
    ): Bitmap? {
        val spec = NeuralModelSpec.REAL_ESRGAN_X4PLUS
        if (!hasEnoughMemoryForInference() || !isModelAvailable(context, spec)) return null
        val work = downscaleIfNeeded(source, 512)
        val out = runOnnxTiled(context, spec, work, expectedScale = 4, onProgress = onProgress)
        if (work !== source && !work.isRecycled) work.recycle()
        return out
    }

    private fun runOnnxTiled(
        context: Context,
        spec: NeuralModelSpec,
        input: Bitmap,
        expectedScale: Int,
        onProgress: (Float) -> Unit = {}
    ): Bitmap? {
        val session = openOnnxSession(context, spec) ?: return null
        val ortEnv = env ?: return null
        return try {
            val inputName = session.inputNames.firstOrNull() ?: return null
            val inW = input.width
            val inH = input.height
            val tile = spec.defaultTileSize
            val overlap = spec.tileOverlap
            val outW = (inW * expectedScale).coerceAtMost(MAX_NEURAL_OUTPUT_DIM)
            val outH = (inH * expectedScale).coerceAtMost(MAX_NEURAL_OUTPUT_DIM)
            val scaleX = outW.toFloat() / inW.toFloat()
            val scaleY = outH.toFloat() / inH.toFloat()

            val result = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(result)
            val stride = (tile - overlap).coerceAtLeast(1)
            val totalTilesX = ((inW + stride - 1) / stride).coerceAtLeast(1)
            val totalTilesY = ((inH + stride - 1) / stride).coerceAtLeast(1)
            val totalTiles = totalTilesX * totalTilesY
            var completedTiles = 0
            var y = 0
            while (y < inH) {
                val tileH = min(tile, inH - y)
                var x = 0
                while (x < inW) {
                    val tileW = min(tile, inW - x)
                    val crop = Bitmap.createBitmap(input, x, y, tileW, tileH)
                    val inferred = inferOnnxTile(ortEnv, session, inputName, crop, expectedScale)
                    if (!crop.isRecycled) crop.recycle()
                    if (inferred == null) {
                        if (!result.isRecycled) result.recycle()
                        return null
                    }
                    val dst = Rect(
                        (x * scaleX).roundToInt(),
                        (y * scaleY).roundToInt(),
                        ((x + tileW) * scaleX).roundToInt(),
                        ((y + tileH) * scaleY).roundToInt()
                    )
                    canvas.drawBitmap(inferred, null, dst, null)
                    if (!inferred.isRecycled) inferred.recycle()
                    completedTiles++
                    onProgress((completedTiles.toFloat() / totalTiles.toFloat()).coerceIn(0f, 1f))
                    x += stride
                    if (tileW < tile) break
                }
                y += stride
                if (tileH < tile) break
            }
            result
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { session.close() }
        }
    }

    private fun inferOnnxTile(
        ortEnv: OrtEnvironment,
        session: OrtSession,
        inputName: String,
        tile: Bitmap,
        expectedScale: Int
    ): Bitmap? {
        val w = tile.width
        val h = tile.height
        val floatData = bitmapToChwFloatArray(tile)
        val shape = longArrayOf(1L, 3L, h.toLong(), w.toLong())
        var tensor: OnnxTensor? = null
        var results: OrtSession.Result? = null
        return try {
            tensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatData), shape)
            results = session.run(mapOf(inputName to tensor))
            extractChwBitmap(results[0] as? OnnxTensor, w * expectedScale, h * expectedScale)
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { results?.close() }
            runCatching { tensor?.close() }
        }
    }

    private fun extractChwBitmap(outTensor: OnnxTensor?, targetW: Int, targetH: Int): Bitmap? {
        outTensor ?: return null
        val outShape = outTensor.info.shape
        if (outShape.size != 4 || outShape[1] < 3L) return null
        val oh = outShape[2].toInt().coerceAtLeast(1)
        val ow = outShape[3].toInt().coerceAtLeast(1)
        val outPlane = oh * ow
        val buf = outTensor.floatBuffer
        buf.rewind()
        val outArr = FloatArray(3 * outPlane)
        buf.get(outArr, 0, min(buf.remaining(), outArr.size))
        val outPx = IntArray(outPlane)
        for (i in 0 until outPlane) {
            val r = (outArr[i].coerceIn(0f, 1f) * 255f).roundToInt()
            val g = (outArr[outPlane + i].coerceIn(0f, 1f) * 255f).roundToInt()
            val b = (outArr[2 * outPlane + i].coerceIn(0f, 1f) * 255f).roundToInt()
            outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        val rawOut = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPx, 0, ow, 0, 0, ow, oh)
        }
        return if (ow != targetW || oh != targetH) {
            val scaled = Bitmap.createScaledBitmap(rawOut, targetW, targetH, true)
            rawOut.recycle()
            scaled
        } else rawOut
    }

    private fun bitmapToChwFloatArray(bmp: Bitmap): FloatArray {
        val w = bmp.width
        val h = bmp.height
        val plane = w * h
        val px = IntArray(plane)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val arr = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val p = px[i]
            arr[i] = ((p shr 16) and 0xFF) / 255f
            arr[plane + i] = ((p shr 8) and 0xFF) / 255f
            arr[2 * plane + i] = (p and 0xFF) / 255f
        }
        return arr
    }

    private fun openLiteRtInterpreter(context: Context, spec: NeuralModelSpec): Interpreter? {
        return try {
            val opts = Interpreter.Options().apply { setNumThreads(2) }
            val privateFile = modelFile(context, spec)
            when {
                privateFile.exists() && privateFile.length() > 1024L -> {
                    val mapped = FileInputStream(privateFile).use { fis ->
                        fis.channel.map(FileChannel.MapMode.READ_ONLY, 0, privateFile.length())
                    }
                    Interpreter(mapped, opts)
                }
                hasAssetModel(context, spec.fileName) -> {
                    val bytes = context.assets.open("models/${spec.fileName}").use { it.readBytes() }
                    val direct = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
                    direct.put(bytes)
                    direct.rewind()
                    Interpreter(direct, opts)
                }
                else -> null
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun openOnnxSession(context: Context, spec: NeuralModelSpec): OrtSession? {
        return try {
            val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
            }
            val privateFile = modelFile(context, spec)
            when {
                privateFile.exists() && privateFile.length() > 1024L ->
                    ortEnv.createSession(privateFile.absolutePath, opts)
                hasAssetModel(context, spec.fileName) -> {
                    val bytes = context.assets.open("models/${spec.fileName}").use { it.readBytes() }
                    ortEnv.createSession(bytes, opts)
                }
                else -> null
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun bitmapToRgbFloatBuffer(bitmap: Bitmap, normalizeNeg1To1: Boolean): ByteBuffer {
        val w = bitmap.width
        val h = bitmap.height
        val buf = ByteBuffer.allocateDirect(4 * w * h * 3).order(ByteOrder.nativeOrder())
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        for (p in pixels) {
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            if (normalizeNeg1To1) {
                buf.putFloat(r * 2f - 1f)
                buf.putFloat(g * 2f - 1f)
                buf.putFloat(b * 2f - 1f)
            } else {
                buf.putFloat(r)
                buf.putFloat(g)
                buf.putFloat(b)
            }
        }
        buf.rewind()
        return buf
    }

    private fun hasAssetModel(context: Context, fileName: String): Boolean {
        return runCatching {
            val list = context.assets.list("models") ?: emptyArray()
            list.contains(fileName)
        }.getOrDefault(false)
    }

    private fun downscaleIfNeeded(src: Bitmap, maxDim: Int): Bitmap {
        val m = maxOf(src.width, src.height)
        if (m <= maxDim) return src
        val s = maxDim.toFloat() / m.toFloat()
        return Bitmap.createScaledBitmap(
            src,
            (src.width * s).roundToInt().coerceAtLeast(1),
            (src.height * s).roundToInt().coerceAtLeast(1),
            true
        )
    }

    /**
     * Verifica se um modelo é compatível com o runtime disponível (LiteRT ou ONNX Runtime).
     * Retorna o status atualizado após tentar abrir o modelo no runtime real.
     */
    fun checkRuntimeCompatibility(context: Context, spec: NeuralModelSpec): NeuralModelStatus {
        val status = inspectSingle(context, spec)
        if (!status.isAvailableLocally) {
            return status
        }
        val canOpen = when (spec.runtime) {
            NeuralRuntime.LITERT -> openLiteRtInterpreter(context, spec)?.also { runCatching { it.close() } } != null
            NeuralRuntime.ONNX_RUNTIME -> openOnnxSession(context, spec)?.also { runCatching { it.close() } } != null
        }
        return if (canOpen) {
            status.copy(installState = ModelInstallState.INSTALLED_READY, sourceLocation = "Compatível com runtime")
        } else {
            status.copy(isAvailableLocally = false, installState = ModelInstallState.INCOMPATIBLE, sourceLocation = "Incompatível com runtime")
        }
    }

    /**
     * Prepara um modelo para uso: verifica se está instalado, se não está e autoAuthorized=true,
     * tenta baixar sob demanda. Se autoAuthorized=false, informa que o download precisa de autorização.
     * Esta função é chamada pelos motores de IA antes de executar inferência.
     */
    suspend fun ensureModelAvailable(
        context: Context,
        spec: NeuralModelSpec,
        onProgress: (DownloadProgress) -> Unit = {},
        autoAuthorized: Boolean = false,
        requireWifi: Boolean = false
    ): NeuralModelStatus {
        val current = inspectSingle(context, spec)
        if (current.installState == ModelInstallState.INSTALLED_READY) {
            return current
        }
        if (spec.downloadUrl == null) {
            return current.copy(installState = ModelInstallState.UNAVAILABLE_UPSTREAM)
        }
        if (!autoAuthorized) {
            return current.copy(
                installState = ModelInstallState.NOT_INSTALLED,
                sourceLocation = "Download não autorizado — ative downloads automáticos ou instale manualmente"
            )
        }
        val result = ModelDownloadManager.downloadIfNeeded(
            context = context,
            spec = spec,
            onProgress = onProgress,
            requireWifi = requireWifi,
            autoAuthorized = true
        )
        return when (result) {
            is ModelDownloadResult.Success -> result.status
            is ModelDownloadResult.Failed -> current.copy(
                installState = ModelInstallState.NOT_INSTALLED,
                sourceLocation = "Falha no download: ${result.reason}"
            )
            is ModelDownloadResult.Cancelled -> current.copy(
                installState = ModelInstallState.NOT_INSTALLED,
                sourceLocation = "Download cancelado"
            )
            is ModelDownloadResult.WifiRequired -> current.copy(
                installState = ModelInstallState.NOT_INSTALLED,
                sourceLocation = "Wi-Fi necessário para download"
            )
        }
    }

}
