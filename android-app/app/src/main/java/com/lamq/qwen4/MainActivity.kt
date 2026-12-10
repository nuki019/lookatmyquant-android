package com.lamq.qwen4

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.view.View
import android.widget.ArrayAdapter
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val downloader = ModelDownloader()
    private var downloadJob: Job? = null
    private var genJob: Job? = null
    private var modelLoaded = false

    private lateinit var tvStatus: TextView
    private lateinit var spModelPreset: Spinner
    private lateinit var cbMirror: CheckBox
    private lateinit var btnDownload: MaterialButton
    private lateinit var btnLoad: MaterialButton
    private lateinit var btnResetChat: MaterialButton
    private lateinit var pbDownload: ProgressBar
    private lateinit var tvDownloadInfo: TextView
    private lateinit var cbUseLocalPath: CheckBox
    private lateinit var etLocalPath: EditText
    private lateinit var btnStoragePerm: MaterialButton
    private lateinit var spRouter: Spinner
    private lateinit var spBackend: Spinner
    private lateinit var spLru: Spinner
    private lateinit var cbThinking: CheckBox
    private lateinit var scrollChat: ScrollView
    private lateinit var tvChat: TextView
    private lateinit var tvStats: TextView
    private lateinit var etPrompt: EditText
    private lateinit var btnSend: MaterialButton

    private lateinit var shaderDir: File

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        spModelPreset = findViewById(R.id.spModelPreset)
        cbMirror = findViewById(R.id.cbMirror)
        btnDownload = findViewById(R.id.btnDownload)
        btnLoad = findViewById(R.id.btnLoad)
        btnResetChat = findViewById(R.id.btnResetChat)
        pbDownload = findViewById(R.id.pbDownload)
        tvDownloadInfo = findViewById(R.id.tvDownloadInfo)
        cbUseLocalPath = findViewById(R.id.cbUseLocalPath)
        etLocalPath = findViewById(R.id.etLocalPath)
        btnStoragePerm = findViewById(R.id.btnStoragePerm)
        spRouter = findViewById(R.id.spRouter)
        spBackend = findViewById(R.id.spBackend)
        spLru = findViewById(R.id.spLru)
        cbThinking = findViewById(R.id.cbThinking)
        scrollChat = findViewById(R.id.scrollChat)
        tvChat = findViewById(R.id.tvChat)
        tvStats = findViewById(R.id.tvStats)
        etPrompt = findViewById(R.id.etPrompt)
        btnSend = findViewById(R.id.btnSend)

        shaderDir = LamqEngine.extractShaders(this)

        spModelPreset.adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_dropdown_item,
            ModelPresets.ALL.map { "${it.title} (${it.diskHint})" }
        )
        spRouter.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item,
            listOf("balanced", "fast", "stock")
        )
        spBackend.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item,
            listOf("auto", "vulkan", "cpu")
        )
        spLru.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item,
            listOf("4096M", "6144M", "3072M", "2048M", "1024M", "512M", "256M")
        )

        btnDownload.setOnClickListener { toggleDownload() }
        btnLoad.setOnClickListener { toggleLoadModel() }
        btnResetChat.setOnClickListener {
            if (genJob?.isActive == true) {
                LamqEngine.nativeStop()
                genJob?.cancel()
                btnSend.text = "发送"
            }
            scope.launch(Dispatchers.IO) {
                LamqEngine.nativeResetChat()
                withContext(Dispatchers.Main) {
                    tvChat.text = "[系统] 已开启新对话（上下文记忆已清空）。"
                    tvStats.text = "新对话 | Ctx 0/4096"
                }
            }
        }
        btnSend.setOnClickListener { handleSendOrStop() }
        btnStoragePerm.setOnClickListener { requestAllFilesPermission() }
        updateStoragePermButton()
    }

    override fun onResume() {
        super.onResume()
        updateStoragePermButton()
    }

    private fun hasAllFilesAccess(): Boolean {
        return Build.VERSION.SDK_INT < Build.VERSION_CODES.R || Environment.isExternalStorageManager()
    }

    private fun updateStoragePermButton() {
        btnStoragePerm.text = if (hasAllFilesAccess()) "已授权" else "授权"
    }

    private fun requestAllFilesPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
            try {
                val intent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION).apply {
                    data = Uri.parse("package:$packageName")
                }
                startActivity(intent)
            } catch (_: Exception) {
                startActivity(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
            }
        } else {
            tvStats.text = "已具备本地存储读取权限，可直接加载 /sdcard/... 目录"
        }
    }

    private fun currentPreset(): ModelPreset = ModelPresets.ALL[spModelPreset.selectedItemPosition]

    private fun activeModelDir(): File {
        if (cbUseLocalPath.isChecked) {
            val raw = etLocalPath.text.toString().trim()
            if (raw.isNotEmpty()) return File(raw)
        }
        return modelDirFor(currentPreset())
    }

    private fun modelDirFor(preset: ModelPreset): File {
        val base = getExternalFilesDir("models") ?: File(filesDir, "models")
        return File(base, preset.folderName)
    }

    private fun toggleDownload() {
        if (downloadJob?.isActive == true) {
            downloadJob?.cancel()
            downloadJob = null
            btnDownload.text = "下载 / 续传"
            tvDownloadInfo.text = "已暂停下载（再次点击将自动断点续传）"
            return
        }

        val preset = currentPreset()
        val destDir = modelDirFor(preset)
        val useMirror = cbMirror.isChecked
        btnDownload.text = "暂停下载"
        pbDownload.visibility = View.VISIBLE
        tvDownloadInfo.text = "正在拉取文件清单: ${preset.repoId} ..."

        downloadJob = scope.launch {
            try {
                downloader.downloadRepo(preset.repoId, destDir, useMirror) { prog ->
                    runOnUiThread {
                        val pct = if (prog.totalBytes > 0) ((prog.downloadedBytes * 1000L) / prog.totalBytes).toInt() else 0
                        pbDownload.progress = pct
                        val doneGb = prog.downloadedBytes / (1024.0 * 1024.0 * 1024.0)
                        val totGb = prog.totalBytes / (1024.0 * 1024.0 * 1024.0)
                        val noteSuffix = if (prog.statusNote.isNotEmpty()) " | ${prog.statusNote}" else ""
                        tvDownloadInfo.text = String.format(
                            Locale.US,
                            "[%d/%d] %s — %.2f / %.2f GB (%.1f MB/s)%s",
                            prog.fileIndex, prog.totalFiles, prog.currentFile, doneGb, totGb, prog.speedMBps, noteSuffix
                        )
                    }
                }
                tvDownloadInfo.text = "下载完成！存放路径：${destDir.absolutePath}"
            } catch (e: Exception) {
                tvDownloadInfo.text = "下载中断：${e.message}"
            } finally {
                btnDownload.text = "下载 / 续传"
            }
        }
    }

    private fun toggleLoadModel() {
        if (modelLoaded) {
            LamqEngine.nativeUnload()
            modelLoaded = false
            spModelPreset.isEnabled = true
            spRouter.isEnabled = true
            spBackend.isEnabled = true
            spLru.isEnabled = true
            btnLoad.text = "加载模型"
            tvStatus.text = "已卸载"
            return
        }

        val dir = activeModelDir()
        if (cbUseLocalPath.isChecked && !hasAllFilesAccess()) {
            tvStats.text = "读取 /sdcard 目录需先点击「授权」开启所有文件访问权限"
            requestAllFilesPermission()
            return
        }
        if (!File(dir, "config.json").exists() || !File(dir, "steering.safetensors").exists()) {
            tvStats.text = "未找到完整权重（缺 config.json 或 steering.safetensors）：${dir.absolutePath}"
            return
        }

        val routerMode = spRouter.selectedItem?.toString() ?: "balanced"
        val backendMode = spBackend.selectedItem?.toString() ?: "auto"
        val lruStr = spLru.selectedItem?.toString() ?: "4096M"
        val lruMb = lruStr.removeSuffix("M").toIntOrNull() ?: 4096

        btnLoad.isEnabled = false
        tvStatus.text = "加载中..."
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                LamqEngine.nativeLoadModel(
                    dir.absolutePath, shaderDir.absolutePath,
                    routerMode, backendMode, lruMb, 4096
                )
            }
            btnLoad.isEnabled = true
            if (res.startsWith("OK|")) {
                val parts = res.split("|")
                modelLoaded = true
                spModelPreset.isEnabled = false
                spRouter.isEnabled = false
                spBackend.isEnabled = false
                spLru.isEnabled = false
                btnLoad.text = "卸载模型"
                tvStatus.text = "已就绪"
                tvStats.text = "后端: ${parts.getOrElse(1) { "" }} | 加载耗时: ${parts.getOrElse(2) { "" }} | 路由: $routerMode"
                appendChat("\n[系统] 模型加载成功（${parts.getOrElse(1) { "" }}，路由=$routerMode）。如需切换后端/路由/缓存，请先点「卸载模型」。\n")
            } else {
                tvStatus.text = "加载失败"
                tvStats.text = res
            }
        }
    }

    private fun handleSendOrStop() {
        if (genJob?.isActive == true) {
            LamqEngine.nativeStop()
            return
        }
        if (!modelLoaded) {
            tvStats.text = "请先加载模型"
            return
        }
        val prompt = etPrompt.text.toString().trim()
        if (prompt.isEmpty()) return
        etPrompt.setText("")

        val thinking = cbThinking.isChecked
        appendChat(if (thinking) "\n\n【用户】\n$prompt\n\n【Qwen4】\n【思考】\n" else "\n\n【用户】\n$prompt\n\n【Qwen4】\n")
        btnSend.text = "停止"

        genJob = scope.launch {
            val pendingBytes = java.io.ByteArrayOutputStream()
            val lock = Any()
            var tokenCount = 0
            var firstTokenMs = 0L
            val genStartMs = System.currentTimeMillis()
            var lastUiFlush = 0L

            // Extract only complete UTF-8 sequences, keeping any trailing incomplete multi-byte char in buffer
            fun drainValidUtf8(): String {
                val all = pendingBytes.toByteArray()
                if (all.isEmpty()) return ""
                var validEnd = all.size
                // Check last up to 3 bytes for an incomplete UTF-8 lead/continuation sequence
                var i = all.size - 1
                while (i >= 0 && i >= all.size - 4) {
                    val b = all[i].toInt() and 0xFF
                    if (b < 0x80) break // ASCII ends cleanly
                    if ((b and 0xC0) == 0xC0) {
                        val expectedLen = when {
                            (b and 0xF8) == 0xF0 -> 4
                            (b and 0xF0) == 0xE0 -> 3
                            (b and 0xE0) == 0xC0 -> 2
                            else -> 1
                        }
                        if (all.size - i < expectedLen) {
                            validEnd = i
                        }
                        break
                    }
                    i--
                }
                if (validEnd <= 0) return ""
                val text = String(all, 0, validEnd, Charsets.UTF_8)
                pendingBytes.reset()
                if (validEnd < all.size) {
                    pendingBytes.write(all, validEnd, all.size - validEnd)
                }
                return text
            }

            val stats = withContext(Dispatchers.IO) {
                LamqEngine.nativeGenerate(
                    prompt, 2048, 0.35f, thinking,
                    object : TokenCallback {
                        override fun onTokenBytes(bytes: ByteArray) {
                            val now = System.currentTimeMillis()
                            var flushStr: String? = null
                            var liveTps = 0.0
                            var curToks = 0
                            synchronized(lock) {
                                pendingBytes.write(bytes)
                                tokenCount += 1
                                curToks = tokenCount
                                if (firstTokenMs == 0L) firstTokenMs = now
                                if (now - lastUiFlush >= 60L) {
                                    val drained = drainValidUtf8()
                                    if (drained.isNotEmpty()) {
                                        flushStr = drained
                                        lastUiFlush = now
                                    }
                                    val decSec = ((now - firstTokenMs).coerceAtLeast(1L)) / 1000.0
                                    liveTps = if (curToks > 1) (curToks - 1) / decSec else 0.0
                                }
                            }
                            if (flushStr != null) {
                                val chunk = flushStr!!
                                runOnUiThread {
                                    appendChatSmooth(chunk)
                                    if (curToks > 1) {
                                        tvStats.text = String.format(
                                            Locale.US,
                                            "生成中... %d tok | 实时 %.2f tok/s | 首字 %.1fs",
                                            curToks, liveTps, (firstTokenMs - genStartMs) / 1000.0
                                        )
                                    }
                                }
                            }
                        }
                    }
                )
            }
            val tail = synchronized(lock) {
                val rem = pendingBytes.toByteArray()
                pendingBytes.reset()
                if (rem.isNotEmpty()) String(rem, Charsets.UTF_8) else ""
            }
            if (tail.isNotEmpty()) appendChatSmooth(tail)
            tvStats.text = stats
            btnSend.text = "发送"
        }
    }

    private fun appendChat(text: String) {
        appendChatSmooth(text)
    }

    private fun appendChatSmooth(text: String) {
        val wasAtBottom = !scrollChat.canScrollVertically(1)
        tvChat.append(text)
        if (wasAtBottom) {
            scrollChat.post {
                val targetY = (tvChat.bottom - scrollChat.height).coerceAtLeast(0)
                scrollChat.scrollTo(0, targetY)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        LamqEngine.nativeUnload()
        scope.cancel()
    }
}
