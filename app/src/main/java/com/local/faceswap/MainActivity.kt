package com.local.faceswap

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {
    private lateinit var tvStatus: TextView
    private lateinit var btnDownload: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        
        tvStatus = findViewById(R.id.tvStatus)
        btnDownload = findViewById(R.id.btnDownload)

        // 禁用其他按钮，这一批只测下载和加载
        findViewById<Button>(R.id.btnSelectFace).isEnabled = false
        findViewById<Button>(R.id.btnSelectVideo).isEnabled = false
        findViewById<Button>(R.id.btnStart).isEnabled = false

        btnDownload.setOnClickListener {
            btnDownload.isEnabled = false
            tvStatus.text = "准备下载，请保持屏幕常亮且不要断网..."
            
            lifecycleScope.launch {
                try {
                    // 1. 下载
                    withContext(Dispatchers.IO) {
                        ModelDownloader.download(this@MainActivity) { msg ->
                            runOnUiThread { tvStatus.text = msg }
                        }
                    }
                    
                    // 2. 测试加载（捕获所有错误）
                    tvStatus.text = "下载完成，正在测试加载...\n(因为内存占用大，可能需要几秒钟)"
                    val report = withContext(Dispatchers.IO) {
                        ModelTester.testLoad(this@MainActivity)
                    }
                    tvStatus.text = report
                    
                } catch (e: Throwable) {
                    tvStatus.text = "出错啦：\n${e.message}"
                } finally {
                    btnDownload.isEnabled = true
                }
            }
        }
    }
}
