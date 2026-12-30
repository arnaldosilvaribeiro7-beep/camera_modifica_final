package com.luminacam.app.ai

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.StatFs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.coroutineContext

data class DownloadProgress(
    val specId: String,
    val bytesDownloaded: Long,
    val totalBytes: Long,
    val fraction: Float
)

sealed class ModelDownloadResult {
    data class Success(val status: NeuralModelStatus) : ModelDownloadResult()
    data class Cancelled(val spec: NeuralModelSpec) : ModelDownloadResult()
    data class Failed(val spec: NeuralModelSpec, val reason: String) : ModelDownloadResult()
    data class WifiRequired(val spec: NeuralModelSpec) : ModelDownloadResult()
}

/**
 * Gerenciador real e inteligente de downloads HTTPS de modelos de IA dentro do aplicativo.
 * - Somente URLs HTTPS verificadas (sem URLs inventadas).
 * - Arquivo temporário (.part) com suporte a retomada (HTTP Range).
 * - Verificação SHA-256 quando o hash oficial está disponível.
 * - Renomeação atômica somente após validação completa.
 * - Verificação de espaço livre, cancelamento imediato e limpeza de temporários.
 * - Preferência por Wi-Fi (evita downloads pesados em rede móvel).
 * - Retry automático de downloads com falha (máximo 3 tentativas).
 * - Download sob demanda: verifica se o modelo está instalado antes de baixar.
 */
object ModelDownloadManager {

    private const val MIN_EXTRA_SPACE_BYTES = 24L * 1024L * 1024L
    private const val CONNECT_TIMEOUT_MS = 15_000
    private const val READ_TIMEOUT_MS = 30_000
    private const val MAX_RETRY_ATTEMPTS = 3

    private val cancelFlags = ConcurrentHashMap<String, AtomicBoolean>()

    fun cancel(spec: NeuralModelSpec) {
        cancelFlags[spec.id]?.set(true)
    }

    fun deleteInstalled(context: Context, spec: NeuralModelSpec): Boolean {
        val f = NeuralModelManager.modelFile(context, spec)
        val tmp = tempFile(context, spec)
        var ok = true
        if (tmp.exists()) tmp.delete()
        if (f.exists()) ok = f.delete()
        return ok
    }

    fun availableStorageBytes(context: Context): Long {
        return runCatching {
            val stat = StatFs(NeuralModelManager.modelsDir(context).absolutePath)
            stat.availableBytes
        }.getOrDefault(0L)
    }

    /**
     * Verifica se há conexão ativa por Wi-Fi. Retorna true se o dispositivo
     * estiver conectado via Wi-Fi, false se estiver em rede móvel ou sem rede.
     */
    fun isWifiConnected(context: Context): Boolean {
        return runCatching {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
            val network = cm.activeNetwork
            if (network == null) return@runCatching false
            val caps = cm.getNetworkCapabilities(network) ?: return@runCatching false
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
        }.getOrDefault(false)
    }

    /**
     * Verifica se há qualquer conexão de rede ativa (Wi-Fi ou móvel).
     */
    fun hasAnyNetwork(context: Context): Boolean {
        return runCatching {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
            val network = cm.activeNetwork
            if (network == null) return@runCatching false
            val caps = cm.getNetworkCapabilities(network) ?: return@runCatching false
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
                caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) ||
                caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
        }.getOrDefault(false)
    }

    /**
     * Download com retry automático. Retorna após sucesso, cancelamento,
     * falha definitiva ou exigência de Wi-Fi.
     */
    suspend fun downloadModel(
        context: Context,
        spec: NeuralModelSpec,
        onProgress: (DownloadProgress) -> Unit,
        requireWifi: Boolean = false
    ): ModelDownloadResult = withContext(Dispatchers.IO) {
        if (requireWifi && !isWifiConnected(context)) {
            return@withContext ModelDownloadResult.WifiRequired(spec)
        }

        var lastResult: ModelDownloadResult? = null
        for (attempt in 1..MAX_RETRY_ATTEMPTS) {
            lastResult = attemptDownloadOnce(context, spec, onProgress)
            when (lastResult) {
                is ModelDownloadResult.Success -> return@withContext lastResult
                is ModelDownloadResult.Cancelled -> return@withContext lastResult
                is ModelDownloadResult.WifiRequired -> return@withContext lastResult
                is ModelDownloadResult.Failed -> {
                    if (attempt < MAX_RETRY_ATTEMPTS) {
                        // Aguardo exponencial entre tentativas: 2s, 4s
                        val backoffMs = (2000L * (1L shl (attempt - 1)))
                        delay(backoffMs)
                    }
                }
            }
        }
        lastResult ?: ModelDownloadResult.Failed(spec, "Falha desconhecida ao baixar modelo.")
    }

    private suspend fun attemptDownloadOnce(
        context: Context,
        spec: NeuralModelSpec,
        onProgress: (DownloadProgress) -> Unit
    ): ModelDownloadResult = withContext(Dispatchers.IO) {
        val urlStr = spec.downloadUrl
            ?: return@withContext ModelDownloadResult.Failed(
                spec,
                spec.availabilityNote.ifBlank { "Sem URL oficial verificada para download direto." }
            )

        if (!urlStr.startsWith("https://")) {
            return@withContext ModelDownloadResult.Failed(spec, "Download permitido apenas via HTTPS.")
        }

        val required = (spec.expectedBytes ?: (45L * 1024L * 1024L)) + MIN_EXTRA_SPACE_BYTES
        val freeBytes = availableStorageBytes(context)
        if (freeBytes in 1L until required) {
            return@withContext ModelDownloadResult.Failed(spec, "Espaço insuficiente no armazenamento.")
        }

        val flag = AtomicBoolean(false)
        cancelFlags[spec.id] = flag
        val tmp = tempFile(context, spec)
        val target = NeuralModelManager.modelFile(context, spec)

        var conn: HttpURLConnection? = null
        try {
            val existingLen = if (tmp.exists()) tmp.length() else 0L
            val url = URL(urlStr)
            conn = (url.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = true
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                requestMethod = "GET"
                if (existingLen > 0L) {
                    setRequestProperty("Range", "bytes=$existingLen-")
                }
            }

            val code = conn.responseCode
            val resume = (code == HttpURLConnection.HTTP_PARTIAL && existingLen > 0L)
            if (code != HttpURLConnection.HTTP_OK && !resume) {
                tmp.delete()
                return@withContext ModelDownloadResult.Failed(spec, "Servidor retornou HTTP $code")
            }

            val contentLen = conn.contentLengthLong
            val totalBytes = when {
                resume && contentLen > 0L -> existingLen + contentLen
                contentLen > 0L -> contentLen
                spec.expectedBytes != null -> spec.expectedBytes
                else -> -1L
            }

            var downloaded = if (resume) existingLen else 0L
            conn.inputStream.use { input ->
                FileOutputStream(tmp, resume).use { output ->
                    val buffer = ByteArray(16 * 1024)
                    while (true) {
                        coroutineContext.ensureActive()
                        if (flag.get()) {
                            return@withContext ModelDownloadResult.Cancelled(spec)
                        }
                        val read = input.read(buffer)
                        if (read == -1) break
                        output.write(buffer, 0, read)
                        downloaded += read
                        val frac = if (totalBytes > 0L) (downloaded.toFloat() / totalBytes).coerceIn(0f, 1f) else -1f
                        onProgress(DownloadProgress(spec.id, downloaded, totalBytes, frac))
                    }
                    output.fd.sync()
                }
            }

            if (flag.get()) {
                return@withContext ModelDownloadResult.Cancelled(spec)
            }

            if (!tmp.exists() || tmp.length() < 1024L) {
                tmp.delete()
                return@withContext ModelDownloadResult.Failed(spec, "Arquivo baixado inválido ou vazio.")
            }

            if (spec.expectedSha256 != null) {
                val actualHash = NeuralModelManager.computeSha256(tmp)
                if (!actualHash.equals(spec.expectedSha256, ignoreCase = true)) {
                    tmp.delete()
                    return@withContext ModelDownloadResult.Failed(spec, "Falha na verificação SHA-256.")
                }
            }

            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }

            val verified = NeuralModelManager.verifyModelIntegrity(context, spec)
            if (verified.installState != ModelInstallState.INSTALLED_READY) {
                target.delete()
                return@withContext ModelDownloadResult.Failed(spec, verified.sourceLocation)
            }

            ModelDownloadResult.Success(verified)
        } catch (_: CancellationException) {
            ModelDownloadResult.Cancelled(spec)
        } catch (t: Throwable) {
            ModelDownloadResult.Failed(spec, t.message ?: "Erro de rede ao baixar modelo.")
        } finally {
            cancelFlags.remove(spec.id)
            runCatching { conn?.disconnect() }
        }
    }

    /**
     * Download sob demanda: se o modelo já estiver instalado e pronto, retorna sucesso imediatamente.
     * Caso contrário, inicia o download. Quando requireWifi=true, recusa downloads em rede móvel.
     */
    suspend fun downloadIfNeeded(
        context: Context,
        spec: NeuralModelSpec,
        onProgress: (DownloadProgress) -> Unit,
        requireWifi: Boolean = false,
        autoAuthorized: Boolean = false
    ): ModelDownloadResult = withContext(Dispatchers.IO) {
        val current = NeuralModelManager.inspectSingle(context, spec)
        if (current.installState == ModelInstallState.INSTALLED_READY) {
            return@withContext ModelDownloadResult.Success(current)
        }
        if (!autoAuthorized) {
            return@withContext ModelDownloadResult.Failed(
                spec,
                "Download não autorizado pelo usuário. Ative downloads automáticos nas configurações de IA ou instale manualmente."
            )
        }
        downloadModel(context, spec, onProgress, requireWifi = requireWifi)
    }

    private fun tempFile(context: Context, spec: NeuralModelSpec): File {
        return File(NeuralModelManager.modelsDir(context), "${spec.fileName}.part")
    }
}
