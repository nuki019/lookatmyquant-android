package com.lamq.qwen4

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.coroutines.coroutineContext

data class ModelPreset(
    val title: String,
    val repoId: String,
    val folderName: String,
    val ramHint: String,
    val diskHint: String
)

data class DownloadProgress(
    val currentFile: String,
    val fileIndex: Int,
    val totalFiles: Int,
    val downloadedBytes: Long,
    val totalBytes: Long,
    val speedMBps: Double,
    val statusNote: String = ""
)

object ModelPresets {
    val ALL = listOf(
        ModelPreset(
            title = "3.5GB 极速 Q4_0 重打包版（本地转换，5–7+ tok/s）",
            repoId = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
            folderName = "Qwen4-35B-A3B-3.5GB-Q4_0",
            ramHint = "~3.6 GB RAM",
            diskHint = "~24.8 GB 磁盘"
        ),
        ModelPreset(
            title = "3.5GB 手机冷热分层版（推荐 8–12GB 手机）",
            repoId = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
            folderName = "Qwen4-35B-A3B-3.5GB-split",
            ramHint = "~3.5 GB RAM",
            diskHint = "~18.6 GB 存储"
        ),
        ModelPreset(
            title = "5.3GB 进阶分层版（推荐 12–16GB 手机）",
            repoId = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-13.5GB",
            folderName = "Qwen4-35B-A3B-5.3GB-split",
            ramHint = "~5.3 GB RAM",
            diskHint = "~20.2 GB 存储"
        ),
        ModelPreset(
            title = "14.7GB 甜点全常驻版（仅 24GB 旗舰）",
            repoId = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
            folderName = "Qwen4-35B-A3B-14.7GB",
            ramHint = "~14.7 GB RAM",
            diskHint = "~21.7 GB 存储"
        )
    )
}

class ModelDownloader(
    private val maxConcurrentFiles: Int = 4,
    private val largeFileChunks: Int = 4,
    private val largeFileThresholdBytes: Long = 32L * 1024 * 1024, // >= 32MB uses multi-thread Range chunks
    private val maxRetries: Int = 5
) {
    data class RemoteFile(val path: String, val size: Long)

    suspend fun downloadRepo(
        repoId: String,
        destDir: File,
        useChinaMirror: Boolean,
        onProgress: (DownloadProgress) -> Unit
    ) = withContext(Dispatchers.IO) {
        val primaryHost = if (useChinaMirror) "https://hf-mirror.com" else "https://huggingface.co"
        val fallbackHost = if (useChinaMirror) "https://huggingface.co" else "https://hf-mirror.com"
        if (!destDir.exists()) destDir.mkdirs()

        // 1. Fetch file list with automatic retry
        val files = withRetry("获取文件列表") { attempt ->
            val host = if (attempt >= 3) fallbackHost else primaryHost
            fetchRepoFiles(host, repoId)
        }

        val totalBytes = files.sumOf { it.size }
        val completedBytes = AtomicLong(0L)
        val sessionBytes = AtomicLong(0L)
        val completedFiles = AtomicInteger(0)
        val startTime = System.currentTimeMillis()
        val lastEmit = AtomicLong(0L)

        // Pre-count already finished files
        for (rf in files) {
            val f = File(destDir, rf.path)
            if (f.exists() && f.length() == rf.size) {
                completedBytes.addAndGet(rf.size)
                completedFiles.incrementAndGet()
            }
        }

        fun emitProgress(fileName: String, note: String = "", force: Boolean = false) {
            val now = System.currentTimeMillis()
            val prev = lastEmit.get()
            if (!force && now - prev < 200L) return
            if (!force && !lastEmit.compareAndSet(prev, now)) return
            val elapsedSec = ((now - startTime).coerceAtLeast(1L)) / 1000.0
            val speed = (sessionBytes.get() / (1024.0 * 1024.0)) / elapsedSec
            onProgress(
                DownloadProgress(
                    currentFile = fileName,
                    fileIndex = completedFiles.get(),
                    totalFiles = files.size,
                    downloadedBytes = completedBytes.get().coerceAtMost(totalBytes),
                    totalBytes = totalBytes,
                    speedMBps = speed,
                    statusNote = note
                )
            )
        }

        emitProgress("准备 4 线程并发下载...", force = true)

        // 2. Download small/medium files concurrently (4 threads), large files with 4-way Range chunking
        val smallFiles = files.filter { it.size < largeFileThresholdBytes }
        val largeFiles = files.filter { it.size >= largeFileThresholdBytes }

        val fileSem = Semaphore(maxConcurrentFiles)
        coroutineScope {
            smallFiles.map { rf ->
                async(Dispatchers.IO) {
                    fileSem.withPermit {
                        if (!coroutineContext.isActive) return@withPermit
                        val target = File(destDir, rf.path)
                        if (target.exists() && target.length() == rf.size) return@withPermit
                        downloadSingleWithRetry(
                            primaryHost, fallbackHost, repoId, rf, destDir,
                            completedBytes, sessionBytes, ::emitProgress
                        )
                        completedFiles.incrementAndGet()
                        emitProgress(rf.path, force = true)
                    }
                }
            }.awaitAll()
        }

        // Large files downloaded sequentially with 4-thread Range chunking per file (maximizes bandwidth & avoids disk thrash)
        for (rf in largeFiles) {
            if (!coroutineContext.isActive) break
            val target = File(destDir, rf.path)
            if (target.exists() && target.length() == rf.size) continue
            downloadLargeChunked(
                primaryHost, fallbackHost, repoId, rf, destDir,
                completedBytes, sessionBytes, ::emitProgress
            )
            completedFiles.incrementAndGet()
            emitProgress(rf.path, force = true)
        }
    }

    private suspend fun downloadSingleWithRetry(
        primaryHost: String,
        fallbackHost: String,
        repoId: String,
        rf: RemoteFile,
        destDir: File,
        completedBytes: AtomicLong,
        sessionBytes: AtomicLong,
        emitProgress: (String, String, Boolean) -> Unit
    ) {
        val target = File(destDir, rf.path)
        target.parentFile?.mkdirs()
        val partFile = File(destDir, rf.path + ".part")

        withRetry(rf.path, onRetry = { attempt, err ->
            emitProgress(rf.path, "第 $attempt 次重试: ${err.message}", true)
        }) { attempt ->
            val host = if (attempt >= 3) fallbackHost else primaryHost
            var existing = if (partFile.exists()) partFile.length() else 0L
            if (existing > rf.size) {
                partFile.delete()
                existing = 0L
            }
            val url = URL("$host/$repoId/resolve/main/${rf.path}?download=true")
            val conn = openConn(url, existing, -1L)
            try {
                val code = conn.responseCode
                if (code != HttpURLConnection.HTTP_OK && code != HttpURLConnection.HTTP_PARTIAL) {
                    throw RuntimeException("HTTP $code")
                }
                if (code == HttpURLConnection.HTTP_OK && existing > 0L) {
                    existing = 0L
                }
                RandomAccessFile(partFile, "rw").use { raf ->
                    raf.seek(existing)
                    conn.inputStream.use { input ->
                        val buf = ByteArray(128 * 1024)
                        while (coroutineContext.isActive) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            raf.write(buf, 0, n)
                            existing += n
                            completedBytes.addAndGet(n.toLong())
                            sessionBytes.addAndGet(n.toLong())
                            emitProgress(rf.path, "", false)
                        }
                    }
                }
            } finally {
                conn.disconnect()
            }
            if (coroutineContext.isActive) {
                if (target.exists()) target.delete()
                partFile.renameTo(target)
            }
        }
    }

    private suspend fun downloadLargeChunked(
        primaryHost: String,
        fallbackHost: String,
        repoId: String,
        rf: RemoteFile,
        destDir: File,
        completedBytes: AtomicLong,
        sessionBytes: AtomicLong,
        emitProgress: (String, String, Boolean) -> Unit
    ) {
        val target = File(destDir, rf.path)
        target.parentFile?.mkdirs()
        val partFile = File(destDir, rf.path + ".part")
        // Pre-allocate target part file for parallel random-access chunk writes
        RandomAccessFile(partFile, "rw").use { raf ->
            if (raf.length() != rf.size) raf.setLength(rf.size)
        }

        val chunkSize = (rf.size + largeFileChunks - 1) / largeFileChunks
        coroutineScope {
            (0 until largeFileChunks).map { ci ->
                async(Dispatchers.IO) {
                    val rangeStart = ci * chunkSize
                    val rangeEnd = ((ci + 1) * chunkSize - 1).coerceAtMost(rf.size - 1)
                    if (rangeStart > rangeEnd) return@async

                    val marker = File(destDir, "${rf.path}.c$ci.done")
                    if (marker.exists()) {
                        completedBytes.addAndGet(rangeEnd - rangeStart + 1)
                        return@async
                    }

                    val progFile = File(destDir, "${rf.path}.c$ci.pos")
                    var chunkDone = if (progFile.exists()) {
                        progFile.readText().trim().toLongOrNull()?.coerceIn(0L, rangeEnd - rangeStart + 1) ?: 0L
                    } else 0L
                    if (chunkDone > 0L) completedBytes.addAndGet(chunkDone)

                    withRetry("${rf.path}[#$ci]", onRetry = { attempt, err ->
                        emitProgress(rf.path, "分片#$ci 第 $attempt 次重试: ${err.message}", true)
                    }) { attempt ->
                        val host = if (attempt >= 3) fallbackHost else primaryHost
                        val curStart = rangeStart + chunkDone
                        if (curStart > rangeEnd) return@withRetry

                        val url = URL("$host/$repoId/resolve/main/${rf.path}?download=true")
                        val conn = openConn(url, curStart, rangeEnd)
                        try {
                            val code = conn.responseCode
                            if (code != HttpURLConnection.HTTP_PARTIAL && code != HttpURLConnection.HTTP_OK) {
                                throw RuntimeException("HTTP $code")
                            }
                            if (code == HttpURLConnection.HTTP_OK && curStart > 0L) {
                                // Server ignored Range; only chunk 0 proceeds
                                if (ci > 0) return@withRetry
                                chunkDone = 0L
                            }
                            RandomAccessFile(partFile, "rw").use { raf ->
                                raf.seek(rangeStart + chunkDone)
                                conn.inputStream.use { input ->
                                    val buf = ByteArray(256 * 1024)
                                    var writtenSinceMark = 0L
                                    while (coroutineContext.isActive) {
                                        val n = input.read(buf)
                                        if (n <= 0) break
                                        val remain = (rangeEnd - rangeStart + 1) - chunkDone
                                        val toWrite = n.toLong().coerceAtMost(remain).toInt()
                                        if (toWrite <= 0) break
                                        raf.write(buf, 0, toWrite)
                                        chunkDone += toWrite
                                        writtenSinceMark += toWrite
                                        completedBytes.addAndGet(toWrite.toLong())
                                        sessionBytes.addAndGet(toWrite.toLong())
                                        if (writtenSinceMark >= 4L * 1024 * 1024) {
                                            progFile.writeText(chunkDone.toString())
                                            writtenSinceMark = 0L
                                        }
                                        emitProgress(rf.path, "${largeFileChunks}线程分片加速中", false)
                                    }
                                }
                            }
                            progFile.writeText(chunkDone.toString())
                        } finally {
                            conn.disconnect()
                        }
                    }

                    if (coroutineContext.isActive && chunkDone >= (rangeEnd - rangeStart + 1)) {
                        marker.writeText("ok")
                        progFile.delete()
                    }
                }
            }.awaitAll()
        }

        if (coroutineContext.isActive) {
            if (target.exists()) target.delete()
            partFile.renameTo(target)
            for (ci in 0 until largeFileChunks) {
                File(destDir, "${rf.path}.c$ci.done").delete()
                File(destDir, "${rf.path}.c$ci.pos").delete()
            }
        }
    }

    private fun openConn(url: URL, rangeStart: Long, rangeEnd: Long): HttpURLConnection {
        return (url.openConnection() as HttpURLConnection).apply {
            connectTimeout = 20_000
            readTimeout = 30_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "lamq-android/0.2")
            if (rangeStart > 0L || rangeEnd >= 0L) {
                val hdr = if (rangeEnd >= 0L) "bytes=$rangeStart-$rangeEnd" else "bytes=$rangeStart-"
                setRequestProperty("Range", hdr)
            }
        }
    }

    private suspend fun <T> withRetry(
        label: String,
        onRetry: ((Int, Exception) -> Unit)? = null,
        block: suspend (attempt: Int) -> T
    ): T {
        var lastErr: Exception? = null
        for (attempt in 1..maxRetries) {
            if (!coroutineContext.isActive) throw RuntimeException("用户已取消")
            try {
                return block(attempt)
            } catch (e: Exception) {
                lastErr = e
                if (attempt == maxRetries || !coroutineContext.isActive) break
                onRetry?.invoke(attempt, e)
                val backoffMs = (1000L shl (attempt - 1)).coerceAtMost(16_000L)
                delay(backoffMs)
            }
        }
        throw RuntimeException("$label 连续重试 $maxRetries 次失败: ${lastErr?.message}", lastErr)
    }

    private fun fetchRepoFiles(host: String, repoId: String): List<RemoteFile> {
        val url = URL("$host/api/models/$repoId/tree/main")
        val conn = openConn(url, 0L, -1L)
        try {
            val code = conn.responseCode
            if (code != 200) throw RuntimeException("HTTP $code")
            val body = conn.inputStream.bufferedReader().use { it.readText() }
            val arr = JSONArray(body)
            val out = mutableListOf<RemoteFile>()
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                if (obj.optString("type") != "file") continue
                val path = obj.getString("path")
                if (path.startsWith(".") || path.equals("README.md", ignoreCase = true)) continue
                out.add(RemoteFile(path, obj.optLong("size", 0L)))
            }
            return out.sortedBy { it.size }
        } finally {
            conn.disconnect()
        }
    }
}
