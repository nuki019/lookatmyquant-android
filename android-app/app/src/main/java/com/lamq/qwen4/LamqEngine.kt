package com.lamq.qwen4

import android.content.Context
import java.io.File

interface TokenCallback {
    fun onTokenBytes(bytes: ByteArray)
}

object LamqEngine {
    init {
        System.loadLibrary("lamq_jni")
    }

    external fun nativeLoadModel(
        modelDir: String,
        shaderDir: String,
        routerMode: String,
        backendMode: String,
        lruMb: Int,
        maxContext: Int
    ): String

    external fun nativeGenerate(
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        enableThinking: Boolean,
        callback: TokenCallback
    ): String

    external fun nativeStop()
    external fun nativeResetChat()
    external fun nativeUnload()

    /**
     * Extract bundled Vulkan SPIR-V shaders from APK assets/shaders to internal filesDir/shaders.
     */
    fun extractShaders(context: Context): File {
        val outDir = File(context.filesDir, "shaders")
        if (!outDir.exists()) outDir.mkdirs()
        val assetFiles = context.assets.list("shaders") ?: emptyArray()
        for (name in assetFiles) {
            if (!name.endsWith(".spv")) continue
            val target = File(outDir, name)
            context.assets.open("shaders/$name").use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return outDir
    }
}
