package com.local.faceswap

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.*
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

class MainActivity : AppCompatActivity() {
    private lateinit var tvStatus: TextView
    private lateinit var tvFaceCount: TextView
    private lateinit var tvModelStatus: TextView
    private lateinit var btnSelectFace: Button
    private lateinit var btnSelectVideo: Button
    private lateinit var btnStart: Button
    private lateinit var ivResult: ImageView

    private var faceUris: List<Uri> = emptyList()
    private var videoUri: Uri? = null
    private var engine: SwapEngine? = null
    
    // 🌟 新增：模型是否就绪的状态锁
    private var modelsReady = false

    private lateinit var importDet: ActivityResultLauncher<String>
    private lateinit var importArc: ActivityResultLauncher<String>
    private lateinit var importSwap: ActivityResultLauncher<String>

    private val pickFace = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (!uris.isNullOrEmpty()) {
            faceUris = uris
            tvFaceCount.text = "已选择 ${faceUris.size} 张人脸照片"
            checkReady()
        }
    }

    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            videoUri = uri
            tvStatus.text = "已选目标视频"
            checkReady()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        tvFaceCount = findViewById(R.id.tvFaceCount)
        tvModelStatus = findViewById(R.id.tvModelStatus)
        btnSelectFace = findViewById(R.id.btnSelectFace)
        btnSelectVideo = findViewById(R.id.btnSelectVideo)
        btnStart = findViewById(R.id.btnStart)
        ivResult = findViewById(R.id.ivResult)

        importDet = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            importModel(uri, "det_10g.onnx")
        }
        importArc = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            importModel(uri, "w600k_r50.onnx")
        }
        importSwap = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            importModel(uri, "inswapper_128_fp16.onnx")
        }

        findViewById<Button>(R.id.btnImportDet).setOnClickListener { importDet.launch("*/*") }
        findViewById<Button>(R.id.btnImportArc).setOnClickListener { importArc.launch("*/*") }
        findViewById<Button>(R.id.btnImportSwap).setOnClickListener { importSwap.launch("*/*") }

        btnSelectFace.setOnClickListener { pickFace.launch("image/*") }
        btnSelectVideo.setOnClickListener { pickVideo.launch("video/*") }

        btnStart.setOnClickListener { startTest() }

        updateModelStatus()
    }

    private fun importModel(uri: Uri?, targetName: String) {
        if (uri == null) return
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val destDir = File(filesDir, "models")
                    if (!destDir.exists()) destDir.mkdirs()
                    
                    // 🌟 修复：严格校验输入流
                    val input = contentResolver.openInputStream(uri) ?: error("无法打开所选文件")
                    
                    input.use { inStream ->
                        FileOutputStream(File(destDir, targetName)).use { outStream ->
                            inStream.copyTo(outStream)
                        }
                    }
                }
                updateModelStatus()
                Toast.makeText(this@MainActivity, "导入成功", Toast.LENGTH_SHORT).show()
            } catch (e: Throwable) {
                tvStatus.text = "导入失败：${e.message}"
            }
        }
    }

    private fun updateModelStatus() {
        val destDir = File(filesDir, "models")
        val det = File(destDir, "det_10g.onnx").exists()
        val arc = File(destDir, "w600k_r50.onnx").exists()
        val swp = File(destDir, "inswapper_128_fp16.onnx").exists()

        // 🌟 修复：更新模型状态锁
        modelsReady = det && arc && swp

        tvModelStatus.text = "当前模型仓库：\n" +
                "检测模型: ${if (det) "✅ 已导入" else "❌ 缺失"}\n" +
                "特征模型: ${if (arc) "✅ 已导入" else "❌ 缺失"}\n" +
                "换脸模型: ${if (swp) "✅ 已导入" else "❌ 缺失"}"

        btnSelectFace.isEnabled = modelsReady
        btnSelectVideo.isEnabled = modelsReady
        checkReady()
    }

    private fun checkReady() {
        // 🌟 修复：三重严格判断
        btnStart.isEnabled = modelsReady && faceUris.isNotEmpty() && videoUri != null
    }

    private fun startTest() {
        btnStart.isEnabled = false
        tvStatus.text = "正在测试极速引擎...\n(首次加载可能需要几秒钟)"

        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    if (engine == null) {
                        engine = SwapEngine(File(filesDir, "models").absolutePath)
                    }

                    val bitmaps = faceUris.map { uri ->
                        contentResolver.openInputStream(uri)?.use {
                            BitmapFactory.decodeStream(it)
                        } ?: throw Exception("无法读取照片")
                    }
                    val avgFeature = engine!!.getAvgFaceFeature(bitmaps)

                    val retriever = android.media.MediaMetadataRetriever()
                    retriever.setDataSource(this@MainActivity, videoUri)
                    val firstFrame = retriever.getFrameAtTime(0) ?: throw Exception("无法读取视频帧")
                    retriever.release()

                    var resultBmp: Bitmap? = null
                    val startMs = System.currentTimeMillis()
                    val loopCount = 5
                    for (i in 0 until loopCount) {
                        resultBmp = engine!!.swapFrame(firstFrame, avgFeature)
                    }
                    val endMs = System.currentTimeMillis()

                    val avgMs = (endMs - startMs) / loopCount.toFloat()
                    val fps = if (avgMs > 0) (1000 / avgMs).toInt() else 0

                    withContext(Dispatchers.Main) {
                        ivResult.setImageBitmap(resultBmp)
                        tvStatus.text = "🔥 硬件加速已开启！\n\n" +
                                "单次换脸耗时：${avgMs.toInt()} 毫秒\n" +
                                "理论帧率：$fps 帧/秒 (FPS)\n\n"
                    }
                }
            } catch (e: Throwable) {
                tvStatus.text= "测试失败：\n${e.stackTraceToString()}"
            } finally {
                // 🌟 修复：完毕后根据状态恢复，而不是无脑 true
                checkReady()
            }
        }
    }
}
