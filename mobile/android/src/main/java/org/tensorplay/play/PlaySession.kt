// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0

package org.tensorplay.play

import java.io.Closeable
import java.io.File

/**
 * Zero-Python Android runtime session for TensorPlay `.play v2` executable
 * model archives backed by `libtp_play_jni.so`.
 */
class PlaySession private constructor(private var handle: Long) : Closeable {

    val infoJson: String
        get() {
            checkOpen()
            return nativeGetInfoJson(handle)
        }

    fun outputNumel(index: Int = 0): Long {
        checkOpen()
        return nativeGetOutputNumel(handle, index)
    }

    fun runFloat(input: FloatArray, outputNumel: Int = outputNumel(0).toInt()): FloatArray {
        checkOpen()
        require(outputNumel > 0) { "outputNumel must be positive, got $outputNumel" }
        return nativeRunFloat(handle, input, outputNumel)
    }

    override fun close() {
        val current = handle
        if (current != 0L) {
            handle = 0L
            nativeClose(current)
        }
    }

    private fun checkOpen() {
        check(handle != 0L) { "PlaySession is already closed" }
    }

    companion object {
        init {
            System.loadLibrary("tp_play_jni")
        }

        fun abiVersion(): String = nativeAbiVersion()

        fun lastError(): String = nativeLastError()

        fun setCacheDir(cacheDir: File) {
            nativeSetCacheDir(cacheDir.absolutePath)
        }

        fun open(
            path: String,
            modelName: String? = null,
            verifyCrc32: Boolean = true,
        ): PlaySession {
            val h = nativeOpen(path, modelName, verifyCrc32)
            return PlaySession(h)
        }

        fun openFromBytes(
            bytes: ByteArray,
            modelName: String? = null,
            verifyCrc32: Boolean = true,
        ): PlaySession {
            val h = nativeOpenFromBytes(bytes, modelName, verifyCrc32)
            return PlaySession(h)
        }

        @JvmStatic private external fun nativeAbiVersion(): String
        @JvmStatic private external fun nativeLastError(): String
        @JvmStatic private external fun nativeSetCacheDir(cacheDir: String)
        @JvmStatic private external fun nativeOpen(
            path: String,
            modelName: String?,
            verifyCrc32: Boolean,
        ): Long
        @JvmStatic private external fun nativeOpenFromBytes(
            bytes: ByteArray,
            modelName: String?,
            verifyCrc32: Boolean,
        ): Long
        @JvmStatic private external fun nativeGetInfoJson(handle: Long): String
        @JvmStatic private external fun nativeGetOutputNumel(handle: Long, index: Int): Long
        @JvmStatic private external fun nativeRunFloat(
            handle: Long,
            input: FloatArray,
            outputNumel: Int,
        ): FloatArray
        @JvmStatic private external fun nativeClose(handle: Long)
    }
}
