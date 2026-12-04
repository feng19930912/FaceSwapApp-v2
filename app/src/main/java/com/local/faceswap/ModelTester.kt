package com.local.faceswap

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File

object ModelTester {
    fun testLoad(context: Context): String {
        val dir = File(context.filesDir, "models")
        val env = OrtEnvironment.getEnvironment()
        val sb = StringBuilder()
        
        sb.append("开始测试模型加载...\n")
        for (info in ModelDownloader.MODELS) {
            val file = File(dir, info.name)
            sb.append("正在加载 ${info.name} (${file.length() / 1024 / 1024} MB)... ")
            try {
                // 极简配置，什么高级加速都不加，先看能不能建 Session
                val options = OrtSession.SessionOptions()
                options.setIntraOpNumThreads(2)
                val session = env.createSession(file.absolutePath, options)
                sb.append("✅ 成功\n")
                session.close()
                options.close()
            } catch (t: Throwable) {
                sb.append("❌ 失败: ${t.message}\n")
                return sb.toString() // 只要一个崩了，直接返回结果
            }
        }
        sb.append("🎉 所有模型加载测试通过！")
        return sb.toString()
    }
}
